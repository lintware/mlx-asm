#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_EPILOGUE [[function_constant(0)]];

constexpr constant auto PIXR_M4_TILE = matmul2d_descriptor(
    16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

static inline ushort2 pixr_m4_lane_at(ushort l) {
    return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3));
}

static inline float gelu_approx_s(float v) {
    if (v > 10.0f) return v;
    if (v < -10.0f) return 0.0f;
    return 0.5f * v * (1.0f + tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

static inline half4 m4_to_h4(half4 v) { return v; }
static inline half4 m4_to_h4(bfloat4 v) { return half4(float4(v)); }

template <typename T>
static inline T m4_from_f(float v);
template <>
inline half m4_from_f<half>(float v) { return half(v); }
template <>
inline bfloat m4_from_f<bfloat>(float v) { return bfloat(v); }

kernel void pixr_m4_layout_probe(
    device uint *bad [[buffer(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort width [[threads_per_simdgroup]])
{
    matmul2d<PIXR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    ushort2 c = pixr_m4_lane_at(lane);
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

template <typename AT, typename WT>
kernel void pixr_m4_gemm_dense_t(
    constant uint *cfg [[buffer(0)]],
    device const AT *A [[buffer(1)]],
    device const WT *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const AT *Residual [[buffer(4)]],
    device const AT *Gate [[buffer(5)]],
    device AT *C [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], frame_tokens = cfg[3], split_n = cfg[4];
    uint m0 = tg.y * 64u + (sg >> 1) * 32u + (sg & 1u) * 16u;
    uint n0 = tg.x * 32u;
    ushort2 c = pixr_m4_lane_at(lane);

    matmul2d<PIXR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        half4 a0 = ok0 ? m4_to_h4(*(device const vec<AT, 4> *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? m4_to_h4(*(device const vec<AT, 4> *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < N) ? m4_to_h4(*(device const vec<WT, 4> *)(W + ulong(row) * K + k0 + c.x)) : half4(0.0h);
            R[4 * j + 0] = wv.x; R[4 * j + 1] = wv.y; R[4 * j + 2] = wv.z; R[4 * j + 3] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            float v = D[e] + Bias[col];
            if (FC_EPILOGUE == 1u) {
                v = gelu_approx_s(v);
            } else if (FC_EPILOGUE == 2u) {
                v = fma(v, float(Gate[ulong(r / frame_tokens) * N + col]), float(Residual[ulong(r) * N + col]));
            }
            ulong dst_off = (FC_EPILOGUE == 3u)
                ? ((ulong(col / split_n) * M + r) * split_n + (col % split_n))
                : (ulong(r) * N + col);
            C[dst_off] = m4_from_f<AT>(v);
        }
    }
}

template [[host_name("pixr_m4_gemm_fp16_f16")]]
kernel void pixr_m4_gemm_dense_t<half, half>(
    constant uint *, device const half *, device const half *, device const float *,
    device const half *, device const half *, device half *, uint2, ushort, ushort);
template [[host_name("pixr_m4_gemm_bf16_bf16")]]
kernel void pixr_m4_gemm_dense_t<bfloat, bfloat>(
    constant uint *, device const bfloat *, device const bfloat *, device const float *,
    device const bfloat *, device const bfloat *, device bfloat *, uint2, ushort, ushort);

template <typename AT>
kernel void pixr_m4_gemm_q8g32_t(
    constant uint *cfg [[buffer(0)]],
    device const AT *A [[buffer(1)]],
    device const char *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const float *Bias [[buffer(4)]],
    device const AT *Residual [[buffer(5)]],
    device const AT *Gate [[buffer(6)]],
    device AT *C [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], frame_tokens = cfg[3], split_n = cfg[4];
    uint nb = K >> 5;
    uint m0 = tg.y * 64u + (sg >> 1) * 32u + (sg & 1u) * 16u;
    uint n0 = tg.x * 32u;
    ushort2 c = pixr_m4_lane_at(lane);

    matmul2d<PIXR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        half4 a0 = ok0 ? m4_to_h4(*(device const vec<AT, 4> *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? m4_to_h4(*(device const vec<AT, 4> *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        uint gb = k0 >> 5;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = half4(0.0h);
            if (row < N) {
                half d = Ws[ulong(row) * nb + gb];
                char4 q = *(device const char4 *)(Wq + ulong(row) * K + k0 + c.x);
                wv = half4(q) * d;
            }
            R[4 * j + 0] = wv.x; R[4 * j + 1] = wv.y; R[4 * j + 2] = wv.z; R[4 * j + 3] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            float v = D[e] + Bias[col];
            if (FC_EPILOGUE == 1u) {
                v = gelu_approx_s(v);
            } else if (FC_EPILOGUE == 2u) {
                v = fma(v, float(Gate[ulong(r / frame_tokens) * N + col]), float(Residual[ulong(r) * N + col]));
            }
            ulong dst_off = (FC_EPILOGUE == 3u)
                ? ((ulong(col / split_n) * M + r) * split_n + (col % split_n))
                : (ulong(r) * N + col);
            C[dst_off] = m4_from_f<AT>(v);
        }
    }
}

template [[host_name("pixr_m4_gemm_q8g32_f16")]]
kernel void pixr_m4_gemm_q8g32_t<half>(
    constant uint *, device const half *, device const char *, device const half *,
    device const float *, device const half *, device const half *, device half *, uint2, ushort, ushort);
template [[host_name("pixr_m4_gemm_q8g32_bf16")]]
kernel void pixr_m4_gemm_q8g32_t<bfloat>(
    constant uint *, device const bfloat *, device const char *, device const half *,
    device const float *, device const bfloat *, device const bfloat *, device bfloat *, uint2, ushort, ushort);

template <typename AT>
kernel void pixr_m4_gemm_q8mlx_t(
    constant uint *cfg [[buffer(0)]],
    device const AT *A [[buffer(1)]],
    device const uchar *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const half *Wb [[buffer(4)]],
    device const float *Bias [[buffer(5)]],
    device const AT *Residual [[buffer(6)]],
    device const AT *Gate [[buffer(7)]],
    device AT *C [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], frame_tokens = cfg[3], split_n = cfg[4];
    uint ng = K >> 6;
    uint m0 = tg.y * 64u + (sg >> 1) * 32u + (sg & 1u) * 16u;
    uint n0 = tg.x * 32u;
    ushort2 c = pixr_m4_lane_at(lane);

    matmul2d<PIXR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        half4 a0 = ok0 ? m4_to_h4(*(device const vec<AT, 4> *)(A + ulong(r0) * K + k0 + c.x)) : half4(0.0h);
        half4 a1 = ok1 ? m4_to_h4(*(device const vec<AT, 4> *)(A + ulong(r1) * K + k0 + c.x)) : half4(0.0h);
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        uint gb = k0 >> 6;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = half4(0.0h);
            if (row < N) {
                ulong gi = ulong(row) * ng + gb;
                uchar4 q = *(device const uchar4 *)(Wq + ulong(row) * K + k0 + c.x);
                wv = fma(half4(q), Ws[gi], Wb[gi]);
            }
            R[4 * j + 0] = wv.x; R[4 * j + 1] = wv.y; R[4 * j + 2] = wv.z; R[4 * j + 3] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            float v = D[e] + Bias[col];
            if (FC_EPILOGUE == 1u) {
                v = gelu_approx_s(v);
            } else if (FC_EPILOGUE == 2u) {
                v = fma(v, float(Gate[ulong(r / frame_tokens) * N + col]), float(Residual[ulong(r) * N + col]));
            }
            ulong dst_off = (FC_EPILOGUE == 3u)
                ? ((ulong(col / split_n) * M + r) * split_n + (col % split_n))
                : (ulong(r) * N + col);
            C[dst_off] = m4_from_f<AT>(v);
        }
    }
}

template [[host_name("pixr_m4_gemm_q8mlx_f16")]]
kernel void pixr_m4_gemm_q8mlx_t<half>(
    constant uint *, device const half *, device const uchar *, device const half *,
    device const half *, device const float *, device const half *, device const half *, device half *, uint2, ushort, ushort);
template [[host_name("pixr_m4_gemm_q8mlx_bf16")]]
kernel void pixr_m4_gemm_q8mlx_t<bfloat>(
    constant uint *, device const bfloat *, device const uchar *, device const half *,
    device const half *, device const float *, device const bfloat *, device const bfloat *, device bfloat *, uint2, ushort, ushort);
