#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_EPILOGUE [[function_constant(0)]];

constexpr constant auto TASR_M4_TILE = matmul2d_descriptor(
    16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

static inline ushort2 tasr_m4_lane_at(ushort l) {
    return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3));
}

static inline float tasr_m4_softplus(float x) {
    return max(x, 0.0f) + log(1.0f + exp(-fabs(x)));
}

static inline float tasr_m4_apply_act(float v) {
    if (FC_EPILOGUE == 1u) {
        return tasr_m4_softplus(v - 4.0f) - 0.08f * v - 0.035f;
    } else if (FC_EPILOGUE == 2u) {
        return tasr_m4_softplus(v - 1.0f) - 0.08f * v - 0.3132617f;
    } else if (FC_EPILOGUE == 3u) {
        return v / (1.0f + exp(-v));
    } else if (FC_EPILOGUE == 4u) {
        return 0.25f * tasr_m4_softplus(4.0f * v - 1.0f) - 0.08f * v - 0.07831542f;
    }
    return v;
}

static inline half4 tasr_m4_decode4(ushort w, half s) {
    ushort4 v = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu);
    return (as_type<half4>(v | 0x6400u) - 1032.0h) * s;
}

kernel void tasr_m4_layout_probe(
    device uint *bad [[buffer(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort width [[threads_per_simdgroup]])
{
    matmul2d<TASR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    ushort2 c = tasr_m4_lane_at(lane);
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

static inline void tasr_m4_store_epilogue(
    float val, uint r, uint col, uint N, uint has_bias,
    float scale0, float scale1,
    device const float *Bias,
    device const half *AuxA,
    device const float *AuxB,
    device half *C,
    device half *C2)
{
    float v = has_bias ? (val + Bias[col]) : val;
    ulong off = ulong(r) * N + col;
    if (FC_EPILOGUE >= 1u && FC_EPILOGUE <= 4u) {
        C[off] = half(tasr_m4_apply_act(v));
    } else if (FC_EPILOGUE == 5u) {
        C[off] = half(float(C[off]) + v);
    } else if (FC_EPILOGUE == 6u) {
        float o = float(AuxA[off]);
        float cur = float(C[off]) + v;
        C[off] = half(o + (cur - o) * AuxB[col]);
    } else if (FC_EPILOGUE == 7u) {
        C[off] = half(float(AuxA[off]) + v);
    } else if (FC_EPILOGUE == 8u) {
        C[off] = half(v * scale0);
        C2[off] = half(v * scale1);
    } else {
        C[off] = half(v);
    }
}

kernel void tasr_m4_gemm_f16_64x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const half *AuxA [[buffer(4)]],
    device const float *AuxB [[buffer(5)]],
    device half *C [[buffer(6)]],
    device half *C2 [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint m0 = tg.y * 64u + sg * 16u;
    uint n0 = tg.x * 32u;
    ushort2 c = tasr_m4_lane_at(lane);

    matmul2d<TASR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        uint kc = k0 + c.x;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if ((K & 3u) == 0u && kc + 4u <= K) {
            if (ok0) a0 = *(device const half4 *)(A + ulong(r0) * K + kc);
            if (ok1) a1 = *(device const half4 *)(A + ulong(r1) * K + kc);
        } else {
            for (uint t = 0; t < 4u; ++t) {
                if (kc + t < K) {
                    if (ok0) a0[t] = A[ulong(r0) * K + kc + t];
                    if (ok1) a1[t] = A[ulong(r1) * K + kc + t];
                }
            }
        }
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < N) ? *(device const half4 *)(W + ulong(row) * Kp + kc) : half4(0.0h);
            R[4 * j + 0] = wv.x; R[4 * j + 1] = wv.y; R[4 * j + 2] = wv.z; R[4 * j + 3] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            tasr_m4_store_epilogue(D[e], r, col, N, has_bias, scale0, scale1, Bias, AuxA, AuxB, C, C2);
        }
    }
}

kernel void tasr_m4_gemm_f16_16x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const half *AuxA [[buffer(4)]],
    device const float *AuxB [[buffer(5)]],
    device half *C [[buffer(6)]],
    device half *C2 [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint m0 = tg.y * 16u;
    uint n0 = tg.x * 32u;
    ushort2 c = tasr_m4_lane_at(lane);

    matmul2d<TASR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        uint kc = k0 + c.x;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if ((K & 3u) == 0u && kc + 4u <= K) {
            if (ok0) a0 = *(device const half4 *)(A + ulong(r0) * K + kc);
            if (ok1) a1 = *(device const half4 *)(A + ulong(r1) * K + kc);
        } else {
            for (uint t = 0; t < 4u; ++t) {
                if (kc + t < K) {
                    if (ok0) a0[t] = A[ulong(r0) * K + kc + t];
                    if (ok1) a1[t] = A[ulong(r1) * K + kc + t];
                }
            }
        }
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = (row < N) ? *(device const half4 *)(W + ulong(row) * Kp + kc) : half4(0.0h);
            R[4 * j + 0] = wv.x; R[4 * j + 1] = wv.y; R[4 * j + 2] = wv.z; R[4 * j + 3] = wv.w;
        }
        op.run(L, R, D);
    }

    #pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        uint r = m0 + c.y + ((e >> 2) & 1u) * 8u;
        uint col = n0 + c.x + (e >> 3) * 16u + (e & 3u);
        if (r < M && col < N) {
            tasr_m4_store_epilogue(D[e], r, col, N, has_bias, scale0, scale1, Bias, AuxA, AuxB, C, C2);
        }
    }
}

kernel void tasr_m4_gemm_q4_64x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const uchar *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const float *Bias [[buffer(4)]],
    device const half *AuxA [[buffer(5)]],
    device const float *AuxB [[buffer(6)]],
    device half *C [[buffer(7)]],
    device half *C2 [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint ng = Kp >> 6;
    uint m0 = tg.y * 64u + sg * 16u;
    uint n0 = tg.x * 32u;
    ushort2 c = tasr_m4_lane_at(lane);

    matmul2d<TASR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        uint kc = k0 + c.x;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if ((K & 3u) == 0u && kc + 4u <= K) {
            if (ok0) a0 = *(device const half4 *)(A + ulong(r0) * K + kc);
            if (ok1) a1 = *(device const half4 *)(A + ulong(r1) * K + kc);
        } else {
            for (uint t = 0; t < 4u; ++t) {
                if (kc + t < K) {
                    if (ok0) a0[t] = A[ulong(r0) * K + kc + t];
                    if (ok1) a1[t] = A[ulong(r1) * K + kc + t];
                }
            }
        }
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        uint g = k0 >> 6;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = half4(0.0h);
            if (row < N) {
                half s = Ws[ulong(row) * ng + g];
                ushort pk = *(device const ushort *)(Wq + ulong(row) * (Kp >> 1) + (kc >> 1));
                wv = tasr_m4_decode4(pk, s);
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
            tasr_m4_store_epilogue(D[e], r, col, N, has_bias, scale0, scale1, Bias, AuxA, AuxB, C, C2);
        }
    }
}

kernel void tasr_m4_gemm_q4_16x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const uchar *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const float *Bias [[buffer(4)]],
    device const half *AuxA [[buffer(5)]],
    device const float *AuxB [[buffer(6)]],
    device half *C [[buffer(7)]],
    device half *C2 [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint ng = Kp >> 6;
    uint m0 = tg.y * 16u;
    uint n0 = tg.x * 32u;
    ushort2 c = tasr_m4_lane_at(lane);

    matmul2d<TASR_M4_TILE, execution_simdgroup> op;
    auto L = op.get_left_input_cooperative_tensor<half, half, float>();
    auto R = op.get_right_input_cooperative_tensor<half, half, float>();
    auto D = op.get_destination_cooperative_tensor<decltype(L), decltype(R), float>();
    #pragma unroll
    for (ushort e = 0; e < 16; ++e) D[e] = 0.0f;

    uint r0 = m0 + c.y, r1 = m0 + c.y + 8u;
    bool ok0 = r0 < M, ok1 = r1 < M;
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        uint kc = k0 + c.x;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if ((K & 3u) == 0u && kc + 4u <= K) {
            if (ok0) a0 = *(device const half4 *)(A + ulong(r0) * K + kc);
            if (ok1) a1 = *(device const half4 *)(A + ulong(r1) * K + kc);
        } else {
            for (uint t = 0; t < 4u; ++t) {
                if (kc + t < K) {
                    if (ok0) a0[t] = A[ulong(r0) * K + kc + t];
                    if (ok1) a1[t] = A[ulong(r1) * K + kc + t];
                }
            }
        }
        L[0] = a0.x; L[1] = a0.y; L[2] = a0.z; L[3] = a0.w;
        L[4] = a1.x; L[5] = a1.y; L[6] = a1.z; L[7] = a1.w;
        uint g = k0 >> 6;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            uint row = n0 + c.y + 8u * j;
            half4 wv = half4(0.0h);
            if (row < N) {
                half s = Ws[ulong(row) * ng + g];
                ushort pk = *(device const ushort *)(Wq + ulong(row) * (Kp >> 1) + (kc >> 1));
                wv = tasr_m4_decode4(pk, s);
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
            tasr_m4_store_epilogue(D[e], r, col, N, has_bias, scale0, scale1, Bias, AuxA, AuxB, C, C2);
        }
    }
}
