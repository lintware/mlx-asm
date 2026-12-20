#include <metal_stdlib>
using namespace metal;

constant float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant half2 E2M1_BYTE_LUT[256] = {
    half2(0.0h,0.0h), half2(0.5h,0.0h), half2(1.0h,0.0h), half2(1.5h,0.0h), half2(2.0h,0.0h), half2(3.0h,0.0h), half2(4.0h,0.0h), half2(6.0h,0.0h), half2(-0.0h,0.0h), half2(-0.5h,0.0h), half2(-1.0h,0.0h), half2(-1.5h,0.0h), half2(-2.0h,0.0h), half2(-3.0h,0.0h), half2(-4.0h,0.0h), half2(-6.0h,0.0h),
    half2(0.0h,0.5h), half2(0.5h,0.5h), half2(1.0h,0.5h), half2(1.5h,0.5h), half2(2.0h,0.5h), half2(3.0h,0.5h), half2(4.0h,0.5h), half2(6.0h,0.5h), half2(-0.0h,0.5h), half2(-0.5h,0.5h), half2(-1.0h,0.5h), half2(-1.5h,0.5h), half2(-2.0h,0.5h), half2(-3.0h,0.5h), half2(-4.0h,0.5h), half2(-6.0h,0.5h),
    half2(0.0h,1.0h), half2(0.5h,1.0h), half2(1.0h,1.0h), half2(1.5h,1.0h), half2(2.0h,1.0h), half2(3.0h,1.0h), half2(4.0h,1.0h), half2(6.0h,1.0h), half2(-0.0h,1.0h), half2(-0.5h,1.0h), half2(-1.0h,1.0h), half2(-1.5h,1.0h), half2(-2.0h,1.0h), half2(-3.0h,1.0h), half2(-4.0h,1.0h), half2(-6.0h,1.0h),
    half2(0.0h,1.5h), half2(0.5h,1.5h), half2(1.0h,1.5h), half2(1.5h,1.5h), half2(2.0h,1.5h), half2(3.0h,1.5h), half2(4.0h,1.5h), half2(6.0h,1.5h), half2(-0.0h,1.5h), half2(-0.5h,1.5h), half2(-1.0h,1.5h), half2(-1.5h,1.5h), half2(-2.0h,1.5h), half2(-3.0h,1.5h), half2(-4.0h,1.5h), half2(-6.0h,1.5h),
    half2(0.0h,2.0h), half2(0.5h,2.0h), half2(1.0h,2.0h), half2(1.5h,2.0h), half2(2.0h,2.0h), half2(3.0h,2.0h), half2(4.0h,2.0h), half2(6.0h,2.0h), half2(-0.0h,2.0h), half2(-0.5h,2.0h), half2(-1.0h,2.0h), half2(-1.5h,2.0h), half2(-2.0h,2.0h), half2(-3.0h,2.0h), half2(-4.0h,2.0h), half2(-6.0h,2.0h),
    half2(0.0h,3.0h), half2(0.5h,3.0h), half2(1.0h,3.0h), half2(1.5h,3.0h), half2(2.0h,3.0h), half2(3.0h,3.0h), half2(4.0h,3.0h), half2(6.0h,3.0h), half2(-0.0h,3.0h), half2(-0.5h,3.0h), half2(-1.0h,3.0h), half2(-1.5h,3.0h), half2(-2.0h,3.0h), half2(-3.0h,3.0h), half2(-4.0h,3.0h), half2(-6.0h,3.0h),
    half2(0.0h,4.0h), half2(0.5h,4.0h), half2(1.0h,4.0h), half2(1.5h,4.0h), half2(2.0h,4.0h), half2(3.0h,4.0h), half2(4.0h,4.0h), half2(6.0h,4.0h), half2(-0.0h,4.0h), half2(-0.5h,4.0h), half2(-1.0h,4.0h), half2(-1.5h,4.0h), half2(-2.0h,4.0h), half2(-3.0h,4.0h), half2(-4.0h,4.0h), half2(-6.0h,4.0h),
    half2(0.0h,6.0h), half2(0.5h,6.0h), half2(1.0h,6.0h), half2(1.5h,6.0h), half2(2.0h,6.0h), half2(3.0h,6.0h), half2(4.0h,6.0h), half2(6.0h,6.0h), half2(-0.0h,6.0h), half2(-0.5h,6.0h), half2(-1.0h,6.0h), half2(-1.5h,6.0h), half2(-2.0h,6.0h), half2(-3.0h,6.0h), half2(-4.0h,6.0h), half2(-6.0h,6.0h),
    half2(0.0h,-0.0h), half2(0.5h,-0.0h), half2(1.0h,-0.0h), half2(1.5h,-0.0h), half2(2.0h,-0.0h), half2(3.0h,-0.0h), half2(4.0h,-0.0h), half2(6.0h,-0.0h), half2(-0.0h,-0.0h), half2(-0.5h,-0.0h), half2(-1.0h,-0.0h), half2(-1.5h,-0.0h), half2(-2.0h,-0.0h), half2(-3.0h,-0.0h), half2(-4.0h,-0.0h), half2(-6.0h,-0.0h),
    half2(0.0h,-0.5h), half2(0.5h,-0.5h), half2(1.0h,-0.5h), half2(1.5h,-0.5h), half2(2.0h,-0.5h), half2(3.0h,-0.5h), half2(4.0h,-0.5h), half2(6.0h,-0.5h), half2(-0.0h,-0.5h), half2(-0.5h,-0.5h), half2(-1.0h,-0.5h), half2(-1.5h,-0.5h), half2(-2.0h,-0.5h), half2(-3.0h,-0.5h), half2(-4.0h,-0.5h), half2(-6.0h,-0.5h),
    half2(0.0h,-1.0h), half2(0.5h,-1.0h), half2(1.0h,-1.0h), half2(1.5h,-1.0h), half2(2.0h,-1.0h), half2(3.0h,-1.0h), half2(4.0h,-1.0h), half2(6.0h,-1.0h), half2(-0.0h,-1.0h), half2(-0.5h,-1.0h), half2(-1.0h,-1.0h), half2(-1.5h,-1.0h), half2(-2.0h,-1.0h), half2(-3.0h,-1.0h), half2(-4.0h,-1.0h), half2(-6.0h,-1.0h),
    half2(0.0h,-1.5h), half2(0.5h,-1.5h), half2(1.0h,-1.5h), half2(1.5h,-1.5h), half2(2.0h,-1.5h), half2(3.0h,-1.5h), half2(4.0h,-1.5h), half2(6.0h,-1.5h), half2(-0.0h,-1.5h), half2(-0.5h,-1.5h), half2(-1.0h,-1.5h), half2(-1.5h,-1.5h), half2(-2.0h,-1.5h), half2(-3.0h,-1.5h), half2(-4.0h,-1.5h), half2(-6.0h,-1.5h),
    half2(0.0h,-2.0h), half2(0.5h,-2.0h), half2(1.0h,-2.0h), half2(1.5h,-2.0h), half2(2.0h,-2.0h), half2(3.0h,-2.0h), half2(4.0h,-2.0h), half2(6.0h,-2.0h), half2(-0.0h,-2.0h), half2(-0.5h,-2.0h), half2(-1.0h,-2.0h), half2(-1.5h,-2.0h), half2(-2.0h,-2.0h), half2(-3.0h,-2.0h), half2(-4.0h,-2.0h), half2(-6.0h,-2.0h),
    half2(0.0h,-3.0h), half2(0.5h,-3.0h), half2(1.0h,-3.0h), half2(1.5h,-3.0h), half2(2.0h,-3.0h), half2(3.0h,-3.0h), half2(4.0h,-3.0h), half2(6.0h,-3.0h), half2(-0.0h,-3.0h), half2(-0.5h,-3.0h), half2(-1.0h,-3.0h), half2(-1.5h,-3.0h), half2(-2.0h,-3.0h), half2(-3.0h,-3.0h), half2(-4.0h,-3.0h), half2(-6.0h,-3.0h),
    half2(0.0h,-4.0h), half2(0.5h,-4.0h), half2(1.0h,-4.0h), half2(1.5h,-4.0h), half2(2.0h,-4.0h), half2(3.0h,-4.0h), half2(4.0h,-4.0h), half2(6.0h,-4.0h), half2(-0.0h,-4.0h), half2(-0.5h,-4.0h), half2(-1.0h,-4.0h), half2(-1.5h,-4.0h), half2(-2.0h,-4.0h), half2(-3.0h,-4.0h), half2(-4.0h,-4.0h), half2(-6.0h,-4.0h),
    half2(0.0h,-6.0h), half2(0.5h,-6.0h), half2(1.0h,-6.0h), half2(1.5h,-6.0h), half2(2.0h,-6.0h), half2(3.0h,-6.0h), half2(4.0h,-6.0h), half2(6.0h,-6.0h), half2(-0.0h,-6.0h), half2(-0.5h,-6.0h), half2(-1.0h,-6.0h), half2(-1.5h,-6.0h), half2(-2.0h,-6.0h), half2(-3.0h,-6.0h), half2(-4.0h,-6.0h), half2(-6.0h,-6.0h)
};

struct nc_block_q8 {
    half d;
    char qs[32];
};

struct nc_block_q4a {
    half scale;
    half bias;
    uchar qs[32];
};

struct nc_expert_desc {
    uint w1_shard;
    uint w1s_shard;
    uint w2_shard;
    uint w2s_shard;
    ulong w1_off;
    ulong w1s_off;
    ulong w2_off;
    ulong w2s_off;
};

static inline float bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16);
}

static inline float e8m0_to_f32(uchar e) {
    return e == 0 ? 0.0f : as_type<float>(uint(e) << 23);
}

static inline float e8m0_to_f32_p14(uchar e) {
    return e == 0 ? 0.0f : as_type<float>((uint(e) + 14u) << 23);
}

static inline half e8m0_to_h16_p14(uchar e) {
    int exp = int(e) - 98;
    return (exp > 0 && exp < 31) ? as_type<half>(ushort(exp << 10)) : 0.0h;
}

static inline ushort nc_mma_fm(ushort l) {
    return ((l >> 2) & 4) + ((l >> 1) & 3);
}

static inline ushort nc_mma_fn(ushort l) {
    return ((l >> 2) & 2) * 2 + (l & 1) * 2;
}

static inline uint nc_ld_u32_a2(device const uchar *p) {
    device const ushort *sp = (device const ushort *)p;
    return as_type<uint>(ushort2(sp[0], sp[1]));
}

static inline uint2 nc_ld_u64_a2(device const uchar *p) {
    packed_ushort4 v = *(device const packed_ushort4 *)p;
    return as_type<uint2>(ushort4(v));
}

static inline uint4 nc_ld_u128_a2(device const uchar *p) {
    device const packed_ushort4 *pp = (device const packed_ushort4 *)p;
    return uint4(as_type<uint2>(ushort4(pp[0])), as_type<uint2>(ushort4(pp[1])));
}

static inline float nc_e2m1_dot8_bitf(uint w32, float2 x04, float2 x15, float2 x26, float2 x37) {
    const uint SM = 0x80008000u;
    const uint MM = 0x0E000E00u;
    uint e0 = ((w32 << 12) & SM) | ((w32 << 9) & MM);
    uint e1 = ((w32 <<  8) & SM) | ((w32 << 5) & MM);
    uint e2 = ((w32 <<  4) & SM) | ((w32 << 1) & MM);
    uint e3 = ( w32        & SM) | ((w32 >> 3) & MM);
    float2 d = fma(float2(as_type<half2>(e0)), x04,
               fma(float2(as_type<half2>(e1)), x15,
               fma(float2(as_type<half2>(e2)), x26,
                   float2(as_type<half2>(e3)) * x37)));
    return d.x + d.y;
}

static inline void nc_e2m1_u32_to_h4x2(uint w32, half sc, thread half4 &lo, thread half4 &hi) {
    const uint SM = 0x80008000u;
    const uint MM = 0x0E000E00u;
    half2 h0 = as_type<half2>(((w32 << 12) & SM) | ((w32 << 9) & MM)) * sc;
    half2 h1 = as_type<half2>(((w32 <<  8) & SM) | ((w32 << 5) & MM)) * sc;
    half2 h2 = as_type<half2>(((w32 <<  4) & SM) | ((w32 << 1) & MM)) * sc;
    half2 h3 = as_type<half2>(( w32        & SM) | ((w32 >> 3) & MM)) * sc;
    lo = half4(h0.x, h1.x, h2.x, h3.x);
    hi = half4(h0.y, h1.y, h2.y, h3.y);
}

static inline void nc_mxfp4_nosmem_mma8_h(
    uint2 w64, half sc_h, thread const simdgroup_half8x8 Xm[8], thread simdgroup_float8x8 &mc)
{
    const uint SM = 0x80008000u;
    const uint MM = 0x0E000E00u;
    simdgroup_half8x8 W;
    {
        uint w32 = w64.x;
        half2 h0 = as_type<half2>(((w32 << 12) & SM) | ((w32 << 9) & MM)) * sc_h;
        half2 h1 = as_type<half2>(((w32 <<  8) & SM) | ((w32 << 5) & MM)) * sc_h;
        half2 h2 = as_type<half2>(((w32 <<  4) & SM) | ((w32 << 1) & MM)) * sc_h;
        half2 h3 = as_type<half2>(( w32        & SM) | ((w32 >> 3) & MM)) * sc_h;
        W.thread_elements()[0] = h0.x; W.thread_elements()[1] = h0.y; simdgroup_multiply_accumulate(mc, W, Xm[0], mc);
        W.thread_elements()[0] = h1.x; W.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(mc, W, Xm[1], mc);
        W.thread_elements()[0] = h2.x; W.thread_elements()[1] = h2.y; simdgroup_multiply_accumulate(mc, W, Xm[2], mc);
        W.thread_elements()[0] = h3.x; W.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(mc, W, Xm[3], mc);
    }
    {
        uint w32 = w64.y;
        half2 h0 = as_type<half2>(((w32 << 12) & SM) | ((w32 << 9) & MM)) * sc_h;
        half2 h1 = as_type<half2>(((w32 <<  8) & SM) | ((w32 << 5) & MM)) * sc_h;
        half2 h2 = as_type<half2>(((w32 <<  4) & SM) | ((w32 << 1) & MM)) * sc_h;
        half2 h3 = as_type<half2>(( w32        & SM) | ((w32 >> 3) & MM)) * sc_h;
        W.thread_elements()[0] = h0.x; W.thread_elements()[1] = h0.y; simdgroup_multiply_accumulate(mc, W, Xm[4], mc);
        W.thread_elements()[0] = h1.x; W.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(mc, W, Xm[5], mc);
        W.thread_elements()[0] = h2.x; W.thread_elements()[1] = h2.y; simdgroup_multiply_accumulate(mc, W, Xm[6], mc);
        W.thread_elements()[0] = h3.x; W.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(mc, W, Xm[7], mc);
    }
}

static inline void nc_q8_nosmem_mma8(
    uint4 qu, half d, thread const simdgroup_half8x8 Xm[8], thread simdgroup_float8x8 &mc)
{
    half4 q0 = half4(as_type<char4>(qu.x)) * d;
    half4 q1 = half4(as_type<char4>(qu.y)) * d;
    half4 q2 = half4(as_type<char4>(qu.z)) * d;
    half4 q3 = half4(as_type<char4>(qu.w)) * d;
    simdgroup_half8x8 W;
    W.thread_elements()[0] = q0.x; W.thread_elements()[1] = q1.x; simdgroup_multiply_accumulate(mc, W, Xm[0], mc);
    W.thread_elements()[0] = q0.y; W.thread_elements()[1] = q1.y; simdgroup_multiply_accumulate(mc, W, Xm[1], mc);
    W.thread_elements()[0] = q0.z; W.thread_elements()[1] = q1.z; simdgroup_multiply_accumulate(mc, W, Xm[2], mc);
    W.thread_elements()[0] = q0.w; W.thread_elements()[1] = q1.w; simdgroup_multiply_accumulate(mc, W, Xm[3], mc);
    W.thread_elements()[0] = q2.x; W.thread_elements()[1] = q3.x; simdgroup_multiply_accumulate(mc, W, Xm[4], mc);
    W.thread_elements()[0] = q2.y; W.thread_elements()[1] = q3.y; simdgroup_multiply_accumulate(mc, W, Xm[5], mc);
    W.thread_elements()[0] = q2.z; W.thread_elements()[1] = q3.z; simdgroup_multiply_accumulate(mc, W, Xm[6], mc);
    W.thread_elements()[0] = q2.w; W.thread_elements()[1] = q3.w; simdgroup_multiply_accumulate(mc, W, Xm[7], mc);
}

static inline void nc_load_xm_k64(
    device const float *X, uint K, uint T, uint t0, uint k0, ushort fr, ushort fc,
    thread simdgroup_half8x8 Xm[8])
{
    uint cc_x = fr >> 1u, p_x = fr & 1u;
    uint ko = k0 + cc_x * 16u + p_x * 4u;
    uint ta = t0 + fc, tb = ta + 1u;
    half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
    if (ta < T) {
        device const float *xp = X + ulong(ta) * K + ko;
        a0 = half4(*(device const float4 *)(xp));
        a1 = half4(*(device const float4 *)(xp + 8u));
    }
    if (tb < T) {
        device const float *xp = X + ulong(tb) * K + ko;
        b0 = half4(*(device const float4 *)(xp));
        b1 = half4(*(device const float4 *)(xp + 8u));
    }
    Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
    Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
    Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
    Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
    Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
    Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
    Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
    Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
}

static inline float nc_q8_dot16(uint4 qu, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 s = fma(float4(as_type<char4>(qu.x)), x0,
               fma(float4(as_type<char4>(qu.y)), x1,
               fma(float4(as_type<char4>(qu.z)), x2,
                   float4(as_type<char4>(qu.w)) * x3)));
    return (s.x + s.y) + (s.z + s.w);
}

static inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float nc_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float nc_softplus(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

static inline float nc_clamped_relu2(float x) {
    float c = 16.0f * tanh(x * 0.0625f);
    float r = c > 0.0f ? c : 0.0f;
    return r * r;
}

static inline char4 nc_ld_s4(device const char *p) {
    device const ushort *sp = (device const ushort *)p;
    return as_type<char4>(ushort2(sp[0], sp[1]));
}

kernel void nc_quant_bf16_to_q8(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W_bf16 [[buffer(1)]],
    device char *W_qs [[buffer(2)]],
    device half *W_sc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint K = cfg[0], N = cfg[1];
    uint nb = K >> 5;
    uint b = gid.x;
    uint row = gid.y;
    if (b >= nb || row >= N) return;
    device const ushort *src = W_bf16 + ulong(row) * K + b * 32;
    float vals[32];
    float amax = 0.0f;
    for (uint i = 0; i < 32; ++i) {
        float v = bf16_to_f32(src[i]);
        vals[i] = v;
        amax = max(amax, fabs(v));
    }
    float d = amax / 127.0f;
    float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
    W_sc[ulong(row) * nb + b] = half(d);
    device char *dst = W_qs + ulong(row) * K + b * 32;
    for (uint i = 0; i < 32; ++i) {
        int q = int(rint(vals[i] * inv_d));
        q = clamp(q, -127, 127);
        dst[i] = char(q);
    }
}

kernel void nc_quant_bf16_to_q4a(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W_bf16 [[buffer(1)]],
    device nc_block_q4a *W_q4a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint K = cfg[0], N = cfg[1];
    uint nb = K >> 6;
    uint b = gid.x;
    uint row = gid.y;
    if (b >= nb || row >= N) return;
    device const ushort *src = W_bf16 + ulong(row) * K + b * 64;
    float vals[64];
    float vmin = bf16_to_f32(src[0]);
    float vmax = vmin;
    for (uint i = 0; i < 64; ++i) {
        float v = bf16_to_f32(src[i]);
        vals[i] = v;
        vmin = min(vmin, v);
        vmax = max(vmax, v);
    }
    float scale = (vmax - vmin) / 15.0f;
    float inv_s = scale > 0.0f ? (15.0f / (vmax - vmin)) : 0.0f;
    device nc_block_q4a *dst = W_q4a + ulong(row) * nb + b;
    dst->scale = half(scale);
    dst->bias = half(vmin);
    for (uint i = 0; i < 32; ++i) {
        uint q0 = uint(clamp(int(rint((vals[2 * i] - vmin) * inv_s)), 0, 15));
        uint q1 = uint(clamp(int(rint((vals[2 * i + 1] - vmin) * inv_s)), 0, 15));
        dst->qs[i] = uchar(q0 | (q1 << 4));
    }
}

kernel void nc_quant_bf16_to_q4s(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W_bf16 [[buffer(1)]],
    device uchar *W_qs [[buffer(2)]],
    device half2 *W_sb [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint K = cfg[0], N = cfg[1];
    uint nb = K >> 6;
    uint K2 = K >> 1;
    uint b = gid.x;
    uint row = gid.y;
    if (b >= nb || row >= N) return;
    device const ushort *src = W_bf16 + ulong(row) * K + b * 64;
    float vals[64];
    float vmin = bf16_to_f32(src[0]);
    float vmax = vmin;
    for (uint i = 0; i < 64; ++i) {
        float v = bf16_to_f32(src[i]);
        vals[i] = v;
        vmin = min(vmin, v);
        vmax = max(vmax, v);
    }
    float scale = (vmax - vmin) / 15.0f;
    float inv_s = scale > 0.0f ? (15.0f / (vmax - vmin)) : 0.0f;
    W_sb[ulong(row) * nb + b] = half2(half(scale), half(vmin));
    device uchar *dst = W_qs + ulong(row) * K2 + b * 32;
    for (uint i = 0; i < 32; ++i) {
        uint q0 = uint(clamp(int(rint((vals[2 * i] - vmin) * inv_s)), 0, 15));
        uint q1 = uint(clamp(int(rint((vals[2 * i + 1] - vmin) * inv_s)), 0, 15));
        dst[i] = uchar(q0 | (q1 << 4));
    }
}

kernel void nc_matvec_q4s_4r(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], act = cfg[3];
    uint nb = K >> 6;
    uint K2 = K >> 1;
    uint row0 = (tgpig * 4 + sg) * 4;
    if (row0 >= N) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint b_idx = lane >> 3, p_off = (lane & 7u) * 4;
    for (uint b = b_idx; b < nb; b += 4) {
        uint ko = b * 64 + p_off * 2;
        uint qoff = b * 32 + p_off;
        device const float4 *xp = (device const float4 *)(X + ko);
        float4 x0 = xp[0], x1 = xp[1];
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            uint rr = min(row0 + r, N - 1);
            uchar4 q = *(device const uchar4 *)(W_qs + ulong(rr) * K2 + qoff);
            half2 sb = W_sb[ulong(rr) * nb + b];
            float4 f0 = float4(q.x & 15u, q.x >> 4, q.y & 15u, q.y >> 4);
            float4 f1 = float4(q.z & 15u, q.z >> 4, q.w & 15u, q.w >> 4);
            float v = (dot(f0, x0) + dot(f1, x1)) * float(sb.x) + sx * float(sb.y);
            if (r == 0) a0 += v; else if (r == 1) a1 += v; else if (r == 2) a2 += v; else a3 += v;
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        if (act == 1) {
            a0 = nc_clamped_relu2(a0); a1 = nc_clamped_relu2(a1);
            a2 = nc_clamped_relu2(a2); a3 = nc_clamped_relu2(a3);
        }
        Y[row0] = a0;
        if (row0 + 1 < N) Y[row0 + 1] = a1;
        if (row0 + 2 < N) Y[row0 + 2] = a2;
        if (row0 + 3 < N) Y[row0 + 3] = a3;
    }
}

kernel void nc_matvec_q4s_2r(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], act = cfg[3];
    uint nb = K >> 6;
    uint K2 = K >> 1;
    uint row0 = (tgpig * 4 + sg) * 2;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    device const uchar *q0 = W_qs + ulong(row0) * K2;
    device const uchar *q1 = has1 ? (q0 + K2) : q0;
    device const half2 *s0 = W_sb + ulong(row0) * nb;
    device const half2 *s1 = has1 ? (s0 + nb) : s0;
    float a0 = 0.0f, a1 = 0.0f;
    uint b_idx = lane >> 3, p_off = (lane & 7u) * 4;
    for (uint b = b_idx; b < nb; b += 4) {
        uint ko = b * 64 + p_off * 2;
        uint qoff = b * 32 + p_off;
        device const float4 *xp = (device const float4 *)(X + ko);
        float4 x0 = xp[0], x1 = xp[1];
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        {
            uchar4 q = *(device const uchar4 *)(q0 + qoff);
            half2 sb = s0[b];
            float4 f0 = float4(q.x & 15u, q.x >> 4, q.y & 15u, q.y >> 4);
            float4 f1 = float4(q.z & 15u, q.z >> 4, q.w & 15u, q.w >> 4);
            a0 += (dot(f0, x0) + dot(f1, x1)) * float(sb.x) + sx * float(sb.y);
        }
        if (has1) {
            uchar4 q = *(device const uchar4 *)(q1 + qoff);
            half2 sb = s1[b];
            float4 f0 = float4(q.x & 15u, q.x >> 4, q.y & 15u, q.y >> 4);
            float4 f1 = float4(q.z & 15u, q.z >> 4, q.w & 15u, q.w >> 4);
            a1 += (dot(f0, x0) + dot(f1, x1)) * float(sb.x) + sx * float(sb.y);
        }
    }
    a0 = simd_sum(a0); if (has1) a1 = simd_sum(a1);
    if (lane == 0) {
        if (act == 1) { a0 = nc_clamped_relu2(a0); if (has1) a1 = nc_clamped_relu2(a1); }
        Y[row0] = a0; if (has1) Y[row0 + 1] = a1;
    }
}

kernel void nc_quant_bf16_to_q4s_perm(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W_bf16 [[buffer(1)]],
    device uchar *W_qs [[buffer(2)]],
    device half2 *W_sb [[buffer(3)]],
    device const int *row_map [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint K = cfg[0], N = cfg[1];
    uint nb = K >> 6;
    uint K2 = K >> 1;
    uint b = gid.x;
    uint row = gid.y;
    if (b >= nb || row >= N) return;
    uint src_row = uint(row_map[row]);
    device const ushort *src = W_bf16 + ulong(src_row) * K + b * 64;
    float vals[64];
    float vmin = bf16_to_f32(src[0]);
    float vmax = vmin;
    for (uint i = 0; i < 64; ++i) {
        float v = bf16_to_f32(src[i]);
        vals[i] = v;
        vmin = min(vmin, v);
        vmax = max(vmax, v);
    }
    float scale = (vmax - vmin) / 15.0f;
    float inv_s = scale > 0.0f ? (15.0f / (vmax - vmin)) : 0.0f;
    W_sb[ulong(row) * nb + b] = half2(half(scale), half(vmin));
    device uchar *dst = W_qs + ulong(row) * K2 + b * 32;
    for (uint i = 0; i < 32; ++i) {
        uint q0 = uint(clamp(int(rint((vals[2 * i] - vmin) * inv_s)), 0, 15));
        uint q1 = uint(clamp(int(rint((vals[2 * i + 1] - vmin) * inv_s)), 0, 15));
        dst[i] = uchar(q0 | (q1 << 4));
    }
}

static inline float nc_q4s_dot32_h(uint4 q,
                                   half4 x0, half4 x1, half4 x2, half4 x3,
                                   half4 x4, half4 x5, half4 x6, half4 x7)
{
    half4 a = half4(ushort4(q.x & 15u, (q.x >> 4) & 15u, (q.x >> 8) & 15u, (q.x >> 12) & 15u)) * x0;
    a = fma(half4(ushort4((q.x >> 16) & 15u, (q.x >> 20) & 15u, (q.x >> 24) & 15u, q.x >> 28)), x1, a);
    a = fma(half4(ushort4(q.y & 15u, (q.y >> 4) & 15u, (q.y >> 8) & 15u, (q.y >> 12) & 15u)), x2, a);
    a = fma(half4(ushort4((q.y >> 16) & 15u, (q.y >> 20) & 15u, (q.y >> 24) & 15u, q.y >> 28)), x3, a);
    a = fma(half4(ushort4(q.z & 15u, (q.z >> 4) & 15u, (q.z >> 8) & 15u, (q.z >> 12) & 15u)), x4, a);
    a = fma(half4(ushort4((q.z >> 16) & 15u, (q.z >> 20) & 15u, (q.z >> 24) & 15u, q.z >> 28)), x5, a);
    a = fma(half4(ushort4(q.w & 15u, (q.w >> 4) & 15u, (q.w >> 8) & 15u, (q.w >> 12) & 15u)), x6, a);
    a = fma(half4(ushort4((q.w >> 16) & 15u, (q.w >> 20) & 15u, (q.w >> 24) & 15u, q.w >> 28)), x7, a);
    return float(a.x) + float(a.y) + float(a.z) + float(a.w);
}

kernel void nc_matvec_q4s_short_4r(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const uint4 *E_qs [[buffer(3)]],
    device const half2 *E_sb [[buffer(4)]],
    device const float4 *X [[buffer(5)]],
    device float *Y [[buffer(6)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N_base = cfg[1], N_extra = cfg[3];
    uint N_tot = N_base + N_extra;
    uint nb = K >> 6u;
    uint K32 = K >> 5u;
    uint row0 = (tgpig * 4u + sg) * 4u;
    if (row0 >= N_tot) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, N_tot - 1u);
    uint r2 = min(row0 + 2u, N_tot - 1u);
    uint r3 = min(row0 + 3u, N_tot - 1u);
    device const uint4 *q0 = (r0 < N_base) ? (W_qs + ulong(r0) * K32) : (E_qs + ulong(r0 - N_base) * K32);
    device const uint4 *q1 = (r1 < N_base) ? (W_qs + ulong(r1) * K32) : (E_qs + ulong(r1 - N_base) * K32);
    device const uint4 *q2 = (r2 < N_base) ? (W_qs + ulong(r2) * K32) : (E_qs + ulong(r2 - N_base) * K32);
    device const uint4 *q3 = (r3 < N_base) ? (W_qs + ulong(r3) * K32) : (E_qs + ulong(r3 - N_base) * K32);
    device const half2 *s0 = (r0 < N_base) ? (W_sb + ulong(r0) * nb) : (E_sb + ulong(r0 - N_base) * nb);
    device const half2 *s1 = (r1 < N_base) ? (W_sb + ulong(r1) * nb) : (E_sb + ulong(r1 - N_base) * nb);
    device const half2 *s2 = (r2 < N_base) ? (W_sb + ulong(r2) * nb) : (E_sb + ulong(r2 - N_base) * nb);
    device const half2 *s3 = (r3 < N_base) ? (W_sb + ulong(r3) * nb) : (E_sb + ulong(r3 - N_base) * nb);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint b_idx = lane >> 1u;
    uint hi = lane & 1u;
    for (uint b = b_idx; b < nb; b += 16u) {
        uint qo = b * 2u + hi;
        uint xo = qo * 8u;
        half4 x0 = half4(X[xo + 0u]), x1 = half4(X[xo + 1u]), x2 = half4(X[xo + 2u]), x3 = half4(X[xo + 3u]);
        half4 x4 = half4(X[xo + 4u]), x5 = half4(X[xo + 5u]), x6 = half4(X[xo + 6u]), x7 = half4(X[xo + 7u]);
        half4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        float sx = float(xs.x) + float(xs.y) + float(xs.z) + float(xs.w);
        half2 sb0 = s0[b], sb1 = s1[b], sb2 = s2[b], sb3 = s3[b];
        a0 += nc_q4s_dot32_h(q0[qo], x0, x1, x2, x3, x4, x5, x6, x7) * float(sb0.x) + sx * float(sb0.y);
        a1 += nc_q4s_dot32_h(q1[qo], x0, x1, x2, x3, x4, x5, x6, x7) * float(sb1.x) + sx * float(sb1.y);
        a2 += nc_q4s_dot32_h(q2[qo], x0, x1, x2, x3, x4, x5, x6, x7) * float(sb2.x) + sx * float(sb2.y);
        a3 += nc_q4s_dot32_h(q3[qo], x0, x1, x2, x3, x4, x5, x6, x7) * float(sb3.x) + sx * float(sb3.y);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        Y[row0] = a0;
        if (row0 + 1u < N_tot) Y[row0 + 1u] = a1;
        if (row0 + 2u < N_tot) Y[row0 + 2u] = a2;
        if (row0 + 3u < N_tot) Y[row0 + 3u] = a3;
    }
}

static inline void nc_q4s_nosmem_mma8(
    uint2 qu, half2 sb, thread const simdgroup_half8x8 Xm[8], thread simdgroup_float8x8 &mc)
{
    half d = sb.x, b = sb.y;
    half4 q0 = fma(half4(ushort4(qu.x & 15u, (qu.x >> 4) & 15u, (qu.x >> 8) & 15u, (qu.x >> 12) & 15u)), d, b);
    half4 q1 = fma(half4(ushort4((qu.x >> 16) & 15u, (qu.x >> 20) & 15u, (qu.x >> 24) & 15u, qu.x >> 28)), d, b);
    half4 q2 = fma(half4(ushort4(qu.y & 15u, (qu.y >> 4) & 15u, (qu.y >> 8) & 15u, (qu.y >> 12) & 15u)), d, b);
    half4 q3 = fma(half4(ushort4((qu.y >> 16) & 15u, (qu.y >> 20) & 15u, (qu.y >> 24) & 15u, qu.y >> 28)), d, b);
    simdgroup_half8x8 W;
    W.thread_elements()[0] = q0.x; W.thread_elements()[1] = q1.x; simdgroup_multiply_accumulate(mc, W, Xm[0], mc);
    W.thread_elements()[0] = q0.y; W.thread_elements()[1] = q1.y; simdgroup_multiply_accumulate(mc, W, Xm[1], mc);
    W.thread_elements()[0] = q0.z; W.thread_elements()[1] = q1.z; simdgroup_multiply_accumulate(mc, W, Xm[2], mc);
    W.thread_elements()[0] = q0.w; W.thread_elements()[1] = q1.w; simdgroup_multiply_accumulate(mc, W, Xm[3], mc);
    W.thread_elements()[0] = q2.x; W.thread_elements()[1] = q3.x; simdgroup_multiply_accumulate(mc, W, Xm[4], mc);
    W.thread_elements()[0] = q2.y; W.thread_elements()[1] = q3.y; simdgroup_multiply_accumulate(mc, W, Xm[5], mc);
    W.thread_elements()[0] = q2.z; W.thread_elements()[1] = q3.z; simdgroup_multiply_accumulate(mc, W, Xm[6], mc);
    W.thread_elements()[0] = q2.w; W.thread_elements()[1] = q3.w; simdgroup_multiply_accumulate(mc, W, Xm[7], mc);
}

kernel void nc_matvec_q4s_short_multi(
    constant uint *cfg [[buffer(0)]],
    device const uint2 *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const uint2 *E_qs [[buffer(3)]],
    device const half2 *E_sb [[buffer(4)]],
    device const float *X [[buffer(5)]],
    device float *Y [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N_base = cfg[1], T = cfg[2], N_extra = cfg[3];
    uint N_tot = N_base + N_extra;
    uint ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 16u + fr, row1 = row0 + 8u;
    uint i0 = min(row0, N_tot - 1u), i1 = min(row1, N_tot - 1u);
    device const uint2 *wq0 = (i0 < N_base) ? (W_qs + ulong(i0) * ng * 4u) : (E_qs + ulong(i0 - N_base) * ng * 4u);
    device const uint2 *wq1 = (i1 < N_base) ? (W_qs + ulong(i1) * ng * 4u) : (E_qs + ulong(i1 - N_base) * ng * 4u);
    device const half2 *ws0 = (i0 < N_base) ? (W_sb + ulong(i0) * ng) : (E_sb + ulong(i0 - N_base) * ng);
    device const half2 *ws1 = (i1 < N_base) ? (W_sb + ulong(i1) * ng) : (E_sb + ulong(i1 - N_base) * ng);
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint g_per = ng >> 2u;
    uint g0 = sg * g_per;
    uint g1 = (sg == 3u) ? ng : (g0 + g_per);
    uint g = g0;
    for (; g + 1u < g1; g += 2u) {
        uint woff0 = g * 4u + cc, woff1 = (g + 1u) * 4u + cc;
        uint2 qa0 = wq0[woff0], qb0 = wq1[woff0];
        uint2 qa1 = wq0[woff1], qb1 = wq1[woff1];
        half2 sa0 = ws0[g], sb0 = ws1[g];
        half2 sa1 = ws0[g + 1u], sb1 = ws1[g + 1u];
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q4s_nosmem_mma8(qa0, sa0, Xm, mc0);
        nc_q4s_nosmem_mma8(qb0, sb0, Xm, mc1);
        nc_load_xm_k64(X, K, T, t0, (g + 1u) * 64u, fr, fc, Xm);
        nc_q4s_nosmem_mma8(qa1, sa1, Xm, mc0);
        nc_q4s_nosmem_mma8(qb1, sb1, Xm, mc1);
    }
    if (g < g1) {
        uint woff = g * 4u + cc;
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q4s_nosmem_mma8(wq0[woff], ws0[g], Xm, mc0);
        nc_q4s_nosmem_mma8(wq1[woff], ws1[g], Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0 * 4 + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0 * 4 + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1 * 4 + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1 * 4 + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        uint row = (sg == 0u) ? row0 : row1;
        uint base = sg * 256u + lane * 2u;
        float s0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float s1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        uint ta = t0 + fc, tb = ta + 1u;
        if (row < N_tot) {
            if (ta < T) Y[ulong(ta) * N_tot + row] = s0;
            if (tb < T) Y[ulong(tb) * N_tot + row] = s1;
        }
    }
}

kernel void nc_embed_init(
    constant uint *cfg [[buffer(0)]],
    device const int *tok_ids [[buffer(1)]],
    device const ushort *emb_w [[buffer(2)]],
    device float *streams [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint D = cfg[0], T = cfg[1];
    uint d = gid.x;
    uint t = gid.y;
    if (d >= D || t >= T) return;
    int tid = tok_ids[t];
    float v = bf16_to_f32(emb_w[ulong(tid) * D + d]);
    ulong base = ulong(t) * 3 * D + d;
    streams[base] = v;
    streams[base + D] = v;
    streams[base + 2 * D] = v;
}

kernel void nc_embed_init_read_norm(
    constant uint *cfg [[buffer(0)]],
    device const int *tok_ids [[buffer(1)]],
    device const ushort *emb_w [[buffer(2)]],
    device const ushort *read_logit [[buffer(3)]],
    device const ushort *norm_w [[buffer(4)]],
    device float *streams [[buffer(5)]],
    device float *out [[buffer(6)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint D4 = D >> 2;
    uint t = tgpig;
    int id = tok_ids[t];
    float f0 = nc_sigmoid(bf16_to_f32(read_logit[0]));
    float f1 = nc_sigmoid(bf16_to_f32(read_logit[1]));
    float f2 = nc_sigmoid(bf16_to_f32(read_logit[2]));
    device const ushort *ep = emb_w + ulong(id) * D;
    device float4 *s0 = (device float4 *)(streams + ulong(t) * 3 * D);
    device float4 *s1 = s0 + D4;
    device float4 *s2 = s1 + D4;
    device float4 *dst = (device float4 *)(out + ulong(t) * D);
    device const ushort4 *nw = (device const ushort4 *)norm_w;

    float4 mv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        uint b = idx * 4;
        float4 v = float4(bf16_to_f32(ep[b]), bf16_to_f32(ep[b + 1]),
                          bf16_to_f32(ep[b + 2]), bf16_to_f32(ep[b + 3]));
        s0[idx] = v;
        s1[idx] = v;
        s2[idx] = v;
        float4 m = f0 * v + f1 * v + f2 * v;
        mv[k] = m;
        ss += dot(m, m);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 w = nw[idx];
        float4 wf = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        dst[idx] = mv[k] * inv * wf;
    }
}

kernel void nc_wide_read_norm(
    constant uint *cfg [[buffer(0)]],
    device const float *streams [[buffer(1)]],
    device const ushort *read_logit [[buffer(2)]],
    device const ushort *norm_w [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint D4 = D >> 2;
    uint t = tgpig;
    float f0 = nc_sigmoid(bf16_to_f32(read_logit[0]));
    float f1 = nc_sigmoid(bf16_to_f32(read_logit[1]));
    float f2 = nc_sigmoid(bf16_to_f32(read_logit[2]));
    device const float4 *s0 = (device const float4 *)(streams + ulong(t) * 3 * D);
    device const float4 *s1 = s0 + D4;
    device const float4 *s2 = s1 + D4;
    device float4 *dst = (device float4 *)(out + ulong(t) * D);
    device const ushort4 *nw = (device const ushort4 *)norm_w;

    float4 mv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 m = f0 * s0[idx] + f1 * s1[idx] + f2 * s2[idx];
        mv[k] = m;
        ss += dot(m, m);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 w = nw[idx];
        float4 wf = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        dst[idx] = mv[k] * inv * wf;
    }
}

kernel void nc_wide_read_dual(
    constant uint *cfg [[buffer(0)]],
    device const float *streams [[buffer(1)]],
    device const ushort *r_logit0 [[buffer(2)]],
    device const ushort *norm_w0 [[buffer(3)]],
    device float *out0 [[buffer(4)]],
    device const ushort *r_logit1 [[buffer(5)]],
    device const ushort *norm_w1 [[buffer(6)]],
    device float *out1 [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint D4 = D >> 2;
    uint t = tgpig;
    float a0 = nc_sigmoid(bf16_to_f32(r_logit0[0]));
    float a1 = nc_sigmoid(bf16_to_f32(r_logit0[1]));
    float a2 = nc_sigmoid(bf16_to_f32(r_logit0[2]));
    float b0 = nc_sigmoid(bf16_to_f32(r_logit1[0]));
    float b1 = nc_sigmoid(bf16_to_f32(r_logit1[1]));
    float b2 = nc_sigmoid(bf16_to_f32(r_logit1[2]));
    device const float4 *s0 = (device const float4 *)(streams + ulong(t) * 3 * D);
    device const float4 *s1 = s0 + D4;
    device const float4 *s2 = s1 + D4;
    device float4 *d0 = (device float4 *)(out0 + ulong(t) * D);
    device float4 *d1 = (device float4 *)(out1 + ulong(t) * D);
    device const ushort4 *nw0 = (device const ushort4 *)norm_w0;
    device const ushort4 *nw1 = (device const ushort4 *)norm_w1;

    float4 mv0[3], mv1[3];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 x0 = s0[idx], x1 = s1[idx], x2 = s2[idx];
        float4 m0 = a0 * x0 + a1 * x1 + a2 * x2;
        float4 m1 = b0 * x0 + b1 * x1 + b2 * x2;
        mv0[k] = m0;
        mv1[k] = m1;
        ss0 += dot(m0, m0);
        ss1 += dot(m1, m1);
    }
    ss0 = simd_sum(ss0);
    ss1 = simd_sum(ss1);
    threadgroup float sm0[8], sm1[8];
    if (lane == 0) { sm0[sg] = ss0; sm1[sg] = ss1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v0 = simd_sum(lane < 8 ? sm0[lane] : 0.0f);
        float v1 = simd_sum(lane < 8 ? sm1[lane] : 0.0f);
        if (lane == 0) {
            sm0[0] = rsqrt(v0 / float(D) + 1e-5f);
            sm1[0] = rsqrt(v1 / float(D) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm0[0], inv1 = sm1[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 w0 = nw0[idx];
        ushort4 w1 = nw1[idx];
        float4 wf0 = float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w));
        float4 wf1 = float4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w));
        d0[idx] = mv0[k] * inv0 * wf0;
        d1[idx] = mv1[k] * inv1 * wf1;
    }
}

kernel void nc_wide_write_read_norm(
    constant uint *cfg [[buffer(0)]],
    device float *streams [[buffer(1)]],
    device const float *upd [[buffer(2)]],
    device const float *extra [[buffer(3)]],
    device const ushort *write_logit [[buffer(4)]],
    device const ushort *ret_logit [[buffer(5)]],
    device const ushort *read_logit [[buffer(6)]],
    device const ushort *norm_w [[buffer(7)]],
    device float *out [[buffer(8)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0], has_extra = cfg[2];
    uint D4 = D >> 2;
    uint t = tgpig;
    float w0 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[0]));
    float w1 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[1]));
    float w2 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[2]));
    float r0 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[0]));
    float r1 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[1]));
    float r2 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[2]));
    float f0 = nc_sigmoid(bf16_to_f32(read_logit[0]));
    float f1 = nc_sigmoid(bf16_to_f32(read_logit[1]));
    float f2 = nc_sigmoid(bf16_to_f32(read_logit[2]));

    device float4 *s0 = (device float4 *)(streams + ulong(t) * 3 * D);
    device float4 *s1 = s0 + D4;
    device float4 *s2 = s1 + D4;
    device const float4 *up = (device const float4 *)(upd + ulong(t) * D);
    device const float4 *ep = (device const float4 *)(extra + ulong(t) * D);
    device float4 *dst = (device float4 *)(out + ulong(t) * D);
    device const ushort4 *nw = (device const ushort4 *)norm_w;

    float4 mv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 u = has_extra ? (up[idx] + ep[idx]) : up[idx];
        float4 x0 = s0[idx] * r0 + u * w0;
        float4 x1 = s1[idx] * r1 + u * w1;
        float4 x2 = s2[idx] * r2 + u * w2;
        s0[idx] = x0; s1[idx] = x1; s2[idx] = x2;
        float4 m = f0 * x0 + f1 * x1 + f2 * x2;
        mv[k] = m;
        ss += dot(m, m);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 w = nw[idx];
        float4 wf = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        dst[idx] = mv[k] * inv * wf;
    }
}

kernel void nc_wide_write_read_dual(
    constant uint *cfg [[buffer(0)]],
    device float *streams [[buffer(1)]],
    device const float *upd [[buffer(2)]],
    device const float *extra [[buffer(3)]],
    device const ushort *write_logit [[buffer(4)]],
    device const ushort *ret_logit [[buffer(5)]],
    device const ushort *r_logit0 [[buffer(6)]],
    device const ushort *norm_w0 [[buffer(7)]],
    device float *out0 [[buffer(8)]],
    device const ushort *r_logit1 [[buffer(9)]],
    device const ushort *norm_w1 [[buffer(10)]],
    device float *out1 [[buffer(11)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0], has_extra = cfg[2];
    uint D4 = D >> 2;
    uint t = tgpig;
    float w0 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[0]));
    float w1 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[1]));
    float w2 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[2]));
    float r0 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[0]));
    float r1 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[1]));
    float r2 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[2]));
    float a0 = nc_sigmoid(bf16_to_f32(r_logit0[0]));
    float a1 = nc_sigmoid(bf16_to_f32(r_logit0[1]));
    float a2 = nc_sigmoid(bf16_to_f32(r_logit0[2]));
    float b0 = nc_sigmoid(bf16_to_f32(r_logit1[0]));
    float b1 = nc_sigmoid(bf16_to_f32(r_logit1[1]));
    float b2 = nc_sigmoid(bf16_to_f32(r_logit1[2]));

    device float4 *s0 = (device float4 *)(streams + ulong(t) * 3 * D);
    device float4 *s1 = s0 + D4;
    device float4 *s2 = s1 + D4;
    device const float4 *up = (device const float4 *)(upd + ulong(t) * D);
    device const float4 *ep = (device const float4 *)(extra + ulong(t) * D);
    device float4 *d0 = (device float4 *)(out0 + ulong(t) * D);
    device float4 *d1 = (device float4 *)(out1 + ulong(t) * D);
    device const ushort4 *nw0 = (device const ushort4 *)norm_w0;
    device const ushort4 *nw1 = (device const ushort4 *)norm_w1;

    float4 mv0[3], mv1[3];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 u = has_extra ? (up[idx] + ep[idx]) : up[idx];
        float4 x0 = s0[idx] * r0 + u * w0;
        float4 x1 = s1[idx] * r1 + u * w1;
        float4 x2 = s2[idx] * r2 + u * w2;
        s0[idx] = x0; s1[idx] = x1; s2[idx] = x2;
        float4 m0 = a0 * x0 + a1 * x1 + a2 * x2;
        float4 m1 = b0 * x0 + b1 * x1 + b2 * x2;
        mv0[k] = m0;
        mv1[k] = m1;
        ss0 += dot(m0, m0);
        ss1 += dot(m1, m1);
    }
    ss0 = simd_sum(ss0);
    ss1 = simd_sum(ss1);
    threadgroup float sm0[8], sm1[8];
    if (lane == 0) { sm0[sg] = ss0; sm1[sg] = ss1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v0 = simd_sum(lane < 8 ? sm0[lane] : 0.0f);
        float v1 = simd_sum(lane < 8 ? sm1[lane] : 0.0f);
        if (lane == 0) {
            sm0[0] = rsqrt(v0 / float(D) + 1e-5f);
            sm1[0] = rsqrt(v1 / float(D) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = sm0[0], inv1 = sm1[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 wv0 = nw0[idx];
        ushort4 wv1 = nw1[idx];
        float4 wf0 = float4(bf16_to_f32(wv0.x), bf16_to_f32(wv0.y), bf16_to_f32(wv0.z), bf16_to_f32(wv0.w));
        float4 wf1 = float4(bf16_to_f32(wv1.x), bf16_to_f32(wv1.y), bf16_to_f32(wv1.z), bf16_to_f32(wv1.w));
        d0[idx] = mv0[k] * inv0 * wf0;
        d1[idx] = mv1[k] * inv1 * wf1;
    }
}

kernel void nc_wide_write(
    constant uint *cfg [[buffer(0)]],
    device float *streams [[buffer(1)]],
    device const float *upd [[buffer(2)]],
    device const float *extra [[buffer(3)]],
    device const ushort *write_logit [[buffer(4)]],
    device const ushort *ret_logit [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint D = cfg[0], T = cfg[1], has_extra = cfg[2];
    uint D4 = D >> 2;
    uint d4 = gid.x;
    uint t = gid.y;
    if (d4 >= D4 || t >= T) return;
    float w0 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[0]));
    float w1 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[1]));
    float w2 = 2.0f * nc_sigmoid(bf16_to_f32(write_logit[2]));
    float r0 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[0]));
    float r1 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[1]));
    float r2 = 1.0f - 0.1f * nc_sigmoid(-bf16_to_f32(ret_logit[2]));
    device const float4 *up = (device const float4 *)(upd + ulong(t) * D);
    device const float4 *ep = (device const float4 *)(extra + ulong(t) * D);
    float4 u = has_extra ? (up[d4] + ep[d4]) : up[d4];
    device float4 *s0 = (device float4 *)(streams + ulong(t) * 3 * D);
    s0[d4] = s0[d4] * r0 + u * w0;
    s0[d4 + D4] = s0[d4 + D4] * r1 + u * w1;
    s0[d4 + 2 * D4] = s0[d4 + 2 * D4] * r2 + u * w2;
}

kernel void nc_rms_norm(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const ushort *W [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint t = tgpig;
    device const float4 *src = (device const float4 *)(X + ulong(t) * D);
    device float4 *dst = (device float4 *)(Y + ulong(t) * D);
    device const ushort4 *nw = (device const ushort4 *)W;
    float4 xv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 v = src[idx];
        xv[k] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 w = nw[idx];
        float4 wf = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        dst[idx] = xv[k] * inv * wf;
    }
}

kernel void nc_rms_norm_dual(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const ushort *W0 [[buffer(2)]],
    device float *Y0 [[buffer(3)]],
    device const ushort *W1 [[buffer(4)]],
    device float *Y1 [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint t = tgpig;
    device const float4 *src = (device const float4 *)(X + ulong(t) * D);
    device float4 *d0 = (device float4 *)(Y0 + ulong(t) * D);
    device float4 *d1 = (device float4 *)(Y1 + ulong(t) * D);
    device const ushort4 *nw0 = (device const ushort4 *)W0;
    device const ushort4 *nw1 = (device const ushort4 *)W1;
    float4 xv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 v = src[idx];
        xv[k] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 sv = xv[k] * inv;
        ushort4 w0 = nw0[idx];
        ushort4 w1 = nw1[idx];
        float4 wf0 = float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w));
        float4 wf1 = float4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w));
        d0[idx] = sv * wf0;
        d1[idx] = sv * wf1;
    }
}

kernel void nc_clamped_relu2_buf(
    constant uint *cfg [[buffer(0)]],
    device float *X [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = cfg[0];
    if (gid >= n) return;
    X[gid] = nc_clamped_relu2(X[gid]);
}

kernel void nc_matvec_bf16(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint row0 = (tgpig.x * 4 + sg) * 2;
    uint tok = tgpig.y;
    if (row0 >= N || tok >= T) return;
    bool has1 = (row0 + 1 < N);
    device const packed_ushort4 *w0 = (device const packed_ushort4 *)(W + ulong(row0) * K);
    device const packed_ushort4 *w1 = (device const packed_ushort4 *)(W + ulong(has1 ? (row0 + 1) : row0) * K);
    device const float4 *xp = (device const float4 *)(X + ulong(tok) * K);

    float a0 = 0.0f, a1 = 0.0f;
    uint n4 = K >> 2;
    for (uint k4 = lane; k4 < n4; k4 += 32) {
        float4 xv = xp[k4];
        float4 u = float4(as_type<bfloat4>(ushort4(w0[k4])));
        a0 += dot(u, xv);
        if (has1) {
            float4 v = float4(as_type<bfloat4>(ushort4(w1[k4])));
            a1 += dot(v, xv);
        }
    }
    a0 = simd_sum(a0);
    if (has1) a1 = simd_sum(a1);
    if (lane == 0) {
        if (act == 1) { a0 = nc_clamped_relu2(a0); if (has1) a1 = nc_clamped_relu2(a1); }
        Y[ulong(tok) * N + row0] = a0;
        if (has1) Y[ulong(tok) * N + row0 + 1] = a1;
    }
}

kernel void nc_matvec_bf16_1r(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint row = tgpig.x;
    uint tok = tgpig.y;
    if (row >= N || tok >= T) return;
    device const packed_ushort4 *wp = (device const packed_ushort4 *)(W + ulong(row) * K);
    device const float4 *xp = (device const float4 *)(X + ulong(tok) * K);
    float a = 0.0f;
    uint n4 = K >> 2;
    uint k4 = tid * 2;
    for (; k4 + 1 < n4; k4 += 256) {
        float4 wv0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
        float4 wv1 = float4(as_type<bfloat4>(ushort4(wp[k4 + 1])));
        a += dot(wv0, xp[k4]) + dot(wv1, xp[k4 + 1]);
    }
    if (k4 < n4) {
        float4 wv0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
        a += dot(wv0, xp[k4]);
    }
    a = simd_sum(a);
    threadgroup float sm[4];
    if (lane == 0) sm[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        if (act == 1) tot = nc_clamped_relu2(tot);
        Y[ulong(tok) * N + row] = tot;
    }
}

kernel void nc_matvec_bf16_1r_multi(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint row = tgpig.x;
    uint t0 = tgpig.y * 4u;
    if (row >= N || t0 >= T) return;
    uint tn = min(4u, T - t0);
    device const packed_ushort4 *wp = (device const packed_ushort4 *)(W + ulong(row) * K);
    device const float *xb = X + ulong(t0) * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint n4 = K >> 2;
    uint k4 = tid * 2;
    for (; k4 + 1 < n4; k4 += 256) {
        float4 wv0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
        float4 wv1 = float4(as_type<bfloat4>(ushort4(wp[k4 + 1])));
        uint k = k4 * 4;
        {
            device const float4 *xp = (device const float4 *)(xb + k);
            a0 += dot(wv0, xp[0]) + dot(wv1, xp[1]);
        }
        if (tn > 1) {
            device const float4 *xp = (device const float4 *)(xb + ulong(1) * K + k);
            a1 += dot(wv0, xp[0]) + dot(wv1, xp[1]);
        }
        if (tn > 2) {
            device const float4 *xp = (device const float4 *)(xb + ulong(2) * K + k);
            a2 += dot(wv0, xp[0]) + dot(wv1, xp[1]);
        }
        if (tn > 3) {
            device const float4 *xp = (device const float4 *)(xb + ulong(3) * K + k);
            a3 += dot(wv0, xp[0]) + dot(wv1, xp[1]);
        }
    }
    if (k4 < n4) {
        float4 wv0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
        uint k = k4 * 4;
        a0 += dot(wv0, *(device const float4 *)(xb + k));
        if (tn > 1) a1 += dot(wv0, *(device const float4 *)(xb + ulong(1) * K + k));
        if (tn > 2) a2 += dot(wv0, *(device const float4 *)(xb + ulong(2) * K + k));
        if (tn > 3) a3 += dot(wv0, *(device const float4 *)(xb + ulong(3) * K + k));
    }
    a0 = simd_sum(a0);
    if (tn > 1) a1 = simd_sum(a1);
    if (tn > 2) a2 = simd_sum(a2);
    if (tn > 3) a3 = simd_sum(a3);
    threadgroup float sm[4][4];
    if (lane == 0) {
        sm[0][sg] = a0;
        sm[1][sg] = a1;
        sm[2][sg] = a2;
        sm[3][sg] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < tn) {
        float tot = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
        if (act == 1) tot = nc_clamped_relu2(tot);
        Y[ulong(t0 + tid) * N + row] = tot;
    }
}

kernel void nc_matvec_bf16_multi(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint row = tgpig.x * 4 + sg;
    uint t0 = tgpig.y * 4u;
    if (row >= N || t0 >= T) return;
    uint tn = min(4u, T - t0);
    device const packed_ushort4 *wp = (device const packed_ushort4 *)(W + ulong(row) * K);
    device const float *xb = X + ulong(t0) * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint n4 = K >> 2;
    for (uint k4 = lane; k4 < n4; k4 += 32) {
        float4 wv = float4(as_type<bfloat4>(ushort4(wp[k4])));
        uint k = k4 * 4;
        a0 += dot(wv, *(device const float4 *)(xb + k));
        if (tn > 1) a1 += dot(wv, *(device const float4 *)(xb + ulong(1) * K + k));
        if (tn > 2) a2 += dot(wv, *(device const float4 *)(xb + ulong(2) * K + k));
        if (tn > 3) a3 += dot(wv, *(device const float4 *)(xb + ulong(3) * K + k));
    }
    a0 = simd_sum(a0);
    if (tn > 1) a1 = simd_sum(a1);
    if (tn > 2) a2 = simd_sum(a2);
    if (tn > 3) a3 = simd_sum(a3);
    if (lane == 0) {
        if (act == 1) {
            a0 = nc_clamped_relu2(a0);
            if (tn > 1) a1 = nc_clamped_relu2(a1);
            if (tn > 2) a2 = nc_clamped_relu2(a2);
            if (tn > 3) a3 = nc_clamped_relu2(a3);
        }
        Y[ulong(t0) * N + row] = a0;
        if (tn > 1) Y[ulong(t0 + 1) * N + row] = a1;
        if (tn > 2) Y[ulong(t0 + 2) * N + row] = a2;
        if (tn > 3) Y[ulong(t0 + 3) * N + row] = a3;
    }
}

kernel void nc_matvec_q8_multi(
    constant uint *cfg [[buffer(0)]],
    device const char *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5;
    uint row = tgpig * 4 + sg;
    if (row >= N) return;
    device const char *q0 = W_qs + ulong(row) * K;
    device const half *s0 = W_sc + ulong(row) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint b_idx = lane >> 2;
    uint q_off = (lane & 3u) * 8;
    for (uint b = b_idx; b < nb; b += 8) {
        uint ko = b * 32 + q_off;
        device const char4 *cp = (device const char4 *)(q0 + ko);
        float4 f0 = float4(cp[0]);
        float4 f1 = float4(cp[1]);
        float sc = float(s0[b]);
        {
            device const float *xb = X + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a0 += d * sc;
        }
        if (T > 1) {
            device const float *xb = X + ulong(1) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a1 += d * sc;
        }
        if (T > 2) {
            device const float *xb = X + ulong(2) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a2 += d * sc;
        }
        if (T > 3) {
            device const float *xb = X + ulong(3) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a3 += d * sc;
        }
    }
    a0 = simd_sum(a0);
    if (T > 1) a1 = simd_sum(a1);
    if (T > 2) a2 = simd_sum(a2);
    if (T > 3) a3 = simd_sum(a3);
    if (lane == 0) {
        if (act == 1) {
            a0 = nc_clamped_relu2(a0);
            if (T > 1) a1 = nc_clamped_relu2(a1);
            if (T > 2) a2 = nc_clamped_relu2(a2);
            if (T > 3) a3 = nc_clamped_relu2(a3);
        }
        Y[row] = a0;
        if (T > 1) Y[ulong(1) * N + row] = a1;
        if (T > 2) Y[ulong(2) * N + row] = a2;
        if (T > 3) Y[ulong(3) * N + row] = a3;
    }
}

kernel void nc_matvec_q8_multi_2r(
    constant uint *cfg [[buffer(0)]],
    device const char *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5;
    uint row0 = (tgpig * 4 + sg) * 2;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    device const char *q0 = W_qs + ulong(row0) * K;
    device const char *q1 = has1 ? (q0 + K) : q0;
    device const half *s0 = W_sc + ulong(row0) * nb;
    device const half *s1 = has1 ? (s0 + nb) : s0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    uint b_idx = lane >> 2;
    uint q_off = (lane & 3u) * 8;
    for (uint b = b_idx; b < nb; b += 8) {
        uint ko = b * 32 + q_off;
        device const char4 *cp0 = (device const char4 *)(q0 + ko);
        float4 f0 = float4(cp0[0]), f1 = float4(cp0[1]);
        float sc0 = float(s0[b]);
        device const char4 *cp1 = (device const char4 *)(q1 + ko);
        float4 g0 = float4(cp1[0]), g1 = float4(cp1[1]);
        float sc1 = float(s1[b]);
        {
            device const float *xb = X + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a0 += d0 * sc0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b0 += d1 * sc1;
            }
        }
        if (T > 1) {
            device const float *xb = X + ulong(1) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a1 += d0 * sc0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b1 += d1 * sc1;
            }
        }
        if (T > 2) {
            device const float *xb = X + ulong(2) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a2 += d0 * sc0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b2 += d1 * sc1;
            }
        }
        if (T > 3) {
            device const float *xb = X + ulong(3) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a3 += d0 * sc0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b3 += d1 * sc1;
            }
        }
    }
    a0 = simd_sum(a0); if (has1) b0 = simd_sum(b0);
    if (T > 1) { a1 = simd_sum(a1); if (has1) b1 = simd_sum(b1); }
    if (T > 2) { a2 = simd_sum(a2); if (has1) b2 = simd_sum(b2); }
    if (T > 3) { a3 = simd_sum(a3); if (has1) b3 = simd_sum(b3); }
    if (lane == 0) {
        if (act == 1) {
            a0 = nc_clamped_relu2(a0); if (has1) b0 = nc_clamped_relu2(b0);
            if (T > 1) { a1 = nc_clamped_relu2(a1); if (has1) b1 = nc_clamped_relu2(b1); }
            if (T > 2) { a2 = nc_clamped_relu2(a2); if (has1) b2 = nc_clamped_relu2(b2); }
            if (T > 3) { a3 = nc_clamped_relu2(a3); if (has1) b3 = nc_clamped_relu2(b3); }
        }
        Y[row0] = a0; if (has1) Y[row0 + 1] = b0;
        if (T > 1) { Y[ulong(1) * N + row0] = a1; if (has1) Y[ulong(1) * N + row0 + 1] = b1; }
        if (T > 2) { Y[ulong(2) * N + row0] = a2; if (has1) Y[ulong(2) * N + row0 + 1] = b2; }
        if (T > 3) { Y[ulong(3) * N + row0] = a3; if (has1) Y[ulong(3) * N + row0 + 1] = b3; }
    }
}

kernel void nc_matvec_q4a_multi(
    constant uint *cfg [[buffer(0)]],
    device const nc_block_q4a *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 6;
    uint row = tgpig * 4 + sg;
    if (row >= N) return;
    device const nc_block_q4a *wb = W + ulong(row) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint b_idx = lane >> 3;
    uint p_off = (lane & 7u) * 4;
    for (uint b = b_idx; b < nb; b += 4) {
        uint ko = b * 64 + p_off * 2;
        device const nc_block_q4a &blk = wb[b];
        uchar4 q = *(device const uchar4 *)(blk.qs + p_off);
        float4 f0 = float4(float(q.x & 15u), float(q.x >> 4), float(q.y & 15u), float(q.y >> 4));
        float4 f1 = float4(float(q.z & 15u), float(q.z >> 4), float(q.w & 15u), float(q.w >> 4));
        float sc = float(blk.scale);
        float bs = float(blk.bias);
        {
            device const float *xb = X + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a0 += d * sc + sx * bs;
        }
        if (T > 1) {
            device const float *xb = X + ulong(1) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a1 += d * sc + sx * bs;
        }
        if (T > 2) {
            device const float *xb = X + ulong(2) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a2 += d * sc + sx * bs;
        }
        if (T > 3) {
            device const float *xb = X + ulong(3) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                    + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a3 += d * sc + sx * bs;
        }
    }
    a0 = simd_sum(a0);
    if (T > 1) a1 = simd_sum(a1);
    if (T > 2) a2 = simd_sum(a2);
    if (T > 3) a3 = simd_sum(a3);
    if (lane == 0) {
        if (act == 1) {
            a0 = nc_clamped_relu2(a0);
            if (T > 1) a1 = nc_clamped_relu2(a1);
            if (T > 2) a2 = nc_clamped_relu2(a2);
            if (T > 3) a3 = nc_clamped_relu2(a3);
        }
        Y[row] = a0;
        if (T > 1) Y[ulong(1) * N + row] = a1;
        if (T > 2) Y[ulong(2) * N + row] = a2;
        if (T > 3) Y[ulong(3) * N + row] = a3;
    }
}

kernel void nc_matvec_q4a_multi_2r(
    constant uint *cfg [[buffer(0)]],
    device const nc_block_q4a *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 6;
    uint row0 = (tgpig * 4 + sg) * 2;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    device const nc_block_q4a *w0 = W + ulong(row0) * nb;
    device const nc_block_q4a *w1 = has1 ? (w0 + nb) : w0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    uint b_idx = lane >> 3;
    uint p_off = (lane & 7u) * 4;
    for (uint b = b_idx; b < nb; b += 4) {
        uint ko = b * 64 + p_off * 2;
        device const nc_block_q4a &blk0 = w0[b];
        uchar4 q0 = *(device const uchar4 *)(blk0.qs + p_off);
        float4 f0 = float4(float(q0.x & 15u), float(q0.x >> 4), float(q0.y & 15u), float(q0.y >> 4));
        float4 f1 = float4(float(q0.z & 15u), float(q0.z >> 4), float(q0.w & 15u), float(q0.w >> 4));
        float sc0 = float(blk0.scale), bs0 = float(blk0.bias);

        device const nc_block_q4a &blk1 = w1[b];
        uchar4 q1 = *(device const uchar4 *)(blk1.qs + p_off);
        float4 g0 = float4(float(q1.x & 15u), float(q1.x >> 4), float(q1.y & 15u), float(q1.y >> 4));
        float4 g1 = float4(float(q1.z & 15u), float(q1.z >> 4), float(q1.w & 15u), float(q1.w >> 4));
        float sc1 = float(blk1.scale), bs1 = float(blk1.bias);
        {
            device const float *xb = X + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a0 += d0 * sc0 + sx * bs0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b0 += d1 * sc1 + sx * bs1;
            }
        }
        if (T > 1) {
            device const float *xb = X + ulong(1) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a1 += d0 * sc0 + sx * bs0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b1 += d1 * sc1 + sx * bs1;
            }
        }
        if (T > 2) {
            device const float *xb = X + ulong(2) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a2 += d0 * sc0 + sx * bs0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b2 += d1 * sc1 + sx * bs1;
            }
        }
        if (T > 3) {
            device const float *xb = X + ulong(3) * K + ko;
            float4 x0 = *(device const float4 *)(xb);
            float4 x1 = *(device const float4 *)(xb + 4);
            float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            float d0 = f0.x * x0.x + f0.y * x0.y + f0.z * x0.z + f0.w * x0.w
                     + f1.x * x1.x + f1.y * x1.y + f1.z * x1.z + f1.w * x1.w;
            a3 += d0 * sc0 + sx * bs0;
            if (has1) {
                float d1 = g0.x * x0.x + g0.y * x0.y + g0.z * x0.z + g0.w * x0.w
                         + g1.x * x1.x + g1.y * x1.y + g1.z * x1.z + g1.w * x1.w;
                b3 += d1 * sc1 + sx * bs1;
            }
        }
    }
    a0 = simd_sum(a0); if (has1) b0 = simd_sum(b0);
    if (T > 1) { a1 = simd_sum(a1); if (has1) b1 = simd_sum(b1); }
    if (T > 2) { a2 = simd_sum(a2); if (has1) b2 = simd_sum(b2); }
    if (T > 3) { a3 = simd_sum(a3); if (has1) b3 = simd_sum(b3); }
    if (lane == 0) {
        if (act == 1) {
            a0 = nc_clamped_relu2(a0); if (has1) b0 = nc_clamped_relu2(b0);
            if (T > 1) { a1 = nc_clamped_relu2(a1); if (has1) b1 = nc_clamped_relu2(b1); }
            if (T > 2) { a2 = nc_clamped_relu2(a2); if (has1) b2 = nc_clamped_relu2(b2); }
            if (T > 3) { a3 = nc_clamped_relu2(a3); if (has1) b3 = nc_clamped_relu2(b3); }
        }
        Y[row0] = a0; if (has1) Y[row0 + 1] = b0;
        if (T > 1) { Y[ulong(1) * N + row0] = a1; if (has1) Y[ulong(1) * N + row0 + 1] = b1; }
        if (T > 2) { Y[ulong(2) * N + row0] = a2; if (has1) Y[ulong(2) * N + row0 + 1] = b2; }
        if (T > 3) { Y[ulong(3) * N + row0] = a3; if (has1) Y[ulong(3) * N + row0 + 1] = b3; }
    }
}

kernel void nc_matvec_q8(
    constant uint *cfg [[buffer(0)]],
    device const char *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5;
    uint row0 = (tgpig.x * 4 + sg) * 2;
    uint tok = tgpig.y;
    if (row0 >= N || tok >= T) return;
    bool has1 = (row0 + 1 < N);
    device const char *q0 = W_qs + ulong(row0) * K;
    device const char *q1 = has1 ? (q0 + K) : q0;
    device const half *s0 = W_sc + ulong(row0) * nb;
    device const half *s1 = has1 ? (s0 + nb) : s0;
    device const float *xp = X + ulong(tok) * K;

    float a0 = 0.0f, a1 = 0.0f;
    uint b_idx = lane >> 2;
    uint q_off = (lane & 3u) * 8;
    for (uint b = b_idx; b < nb; b += 8) {
        uint ko = b * 32 + q_off;
        device const float *xb = xp + ko;
        float4 x0 = *(device const float4 *)(xb);
        float4 x1 = *(device const float4 *)(xb + 4);
        {
            device const char4 *cp = (device const char4 *)(q0 + ko);
            char4 c0 = cp[0], c1 = cp[1];
            float dot = float(c0.x) * x0.x + float(c0.y) * x0.y + float(c0.z) * x0.z + float(c0.w) * x0.w
                      + float(c1.x) * x1.x + float(c1.y) * x1.y + float(c1.z) * x1.z + float(c1.w) * x1.w;
            a0 += dot * float(s0[b]);
        }
        if (has1) {
            device const char4 *cp = (device const char4 *)(q1 + ko);
            char4 c0 = cp[0], c1 = cp[1];
            float dot = float(c0.x) * x0.x + float(c0.y) * x0.y + float(c0.z) * x0.z + float(c0.w) * x0.w
                      + float(c1.x) * x1.x + float(c1.y) * x1.y + float(c1.z) * x1.z + float(c1.w) * x1.w;
            a1 += dot * float(s1[b]);
        }
    }
    a0 = simd_sum(a0);
    if (has1) a1 = simd_sum(a1);
    if (lane == 0) {
        if (act == 1) { a0 = nc_clamped_relu2(a0); if (has1) a1 = nc_clamped_relu2(a1); }
        Y[ulong(tok) * N + row0] = a0;
        if (has1) Y[ulong(tok) * N + row0 + 1] = a1;
    }
}

kernel void nc_matvec_q8_1r(
    constant uint *cfg [[buffer(0)]],
    device const char *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5;
    uint row = tgpig.x * 4 + sg;
    uint tok = tgpig.y;
    if (row >= N || tok >= T) return;
    device const char *q0 = W_qs + ulong(row) * K;
    device const half *s0 = W_sc + ulong(row) * nb;
    device const float *xp = X + ulong(tok) * K;

    float a0 = 0.0f;
    uint b_idx = lane >> 2;
    uint q_off = (lane & 3u) * 8;
    for (uint b = b_idx; b < nb; b += 8) {
        uint ko = b * 32 + q_off;
        device const float *xb = xp + ko;
        float4 x0 = *(device const float4 *)(xb);
        float4 x1 = *(device const float4 *)(xb + 4);
        device const char4 *cp = (device const char4 *)(q0 + ko);
        char4 c0 = cp[0], c1 = cp[1];
        float dot = float(c0.x) * x0.x + float(c0.y) * x0.y + float(c0.z) * x0.z + float(c0.w) * x0.w
                  + float(c1.x) * x1.x + float(c1.y) * x1.y + float(c1.z) * x1.z + float(c1.w) * x1.w;
        a0 += dot * float(s0[b]);
    }
    a0 = simd_sum(a0);
    if (lane == 0) {
        if (act == 1) a0 = nc_clamped_relu2(a0);
        Y[ulong(tok) * N + row] = a0;
    }
}

kernel void nc_matvec_q8_u4_1r(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float4 *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5u, n16 = K >> 4u;
    uint row = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (row >= N || tok >= T) return;
    device const uint4 *q0 = W_qs + ulong(row) * n16;
    device const half *s0 = W_sc + ulong(row) * nb;
    device const float4 *xp = X + ulong(tok) * (K >> 2u);
    float a0 = 0.0f;
    for (uint i = lane; i < n16; i += 32u) {
        uint x4 = i * 4u;
        a0 += nc_q8_dot16(q0[i], xp[x4], xp[x4 + 1u], xp[x4 + 2u], xp[x4 + 3u]) * float(s0[i >> 1u]);
    }
    a0 = simd_sum(a0);
    if (lane == 0) {
        if (act == 1u) a0 = nc_clamped_relu2(a0);
        Y[ulong(tok) * N + row] = a0;
    }
}

kernel void nc_matvec_q8_regmma_s4_1t(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5u, ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 8u + fr;
    uint i0 = min(row0, N - 1u);
    device const uint4 *wq0 = W_qs + ulong(i0) * ng * 4u;
    device const half *wd0 = W_sc + ulong(i0) * nb;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < ng; g += 4u) {
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(wq0[g * 4u + cc], wd0[g * 2u + (cc >> 1u)], Xm, mc);
    }
    threadgroup float red[4 * 64];
    red[sg * 64u + lane * 2u + 0u] = mc.thread_elements()[0];
    red[sg * 64u + lane * 2u + 1u] = mc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && row0 < N) {
        float s0 = red[lane * 2u] + red[64u + lane * 2u] + red[128u + lane * 2u] + red[192u + lane * 2u];
        float s1 = red[lane * 2u + 1u] + red[64u + lane * 2u + 1u] + red[128u + lane * 2u + 1u] + red[192u + lane * 2u + 1u];
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + fc, tb = ta + 1u;
        if (ta < T) Y[ulong(ta) * N + row0] = s0;
        if (tb < T) Y[ulong(tb) * N + row0] = s1;
    }
}

kernel void nc_matvec_q8_regmma_s4_2t(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5u, ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 16u + fr, row1 = row0 + 8u;
    uint i0 = min(row0, N - 1u), i1 = min(row1, N - 1u);
    device const uint4 *wq0 = W_qs + ulong(i0) * ng * 4u, *wq1 = W_qs + ulong(i1) * ng * 4u;
    device const half *wd0 = W_sc + ulong(i0) * nb, *wd1 = W_sc + ulong(i1) * nb;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < ng; g += 4u) {
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        uint woff = g * 4u + cc, soff = g * 2u + (cc >> 1u);
        uint4 qu0 = wq0[woff], qu1 = wq1[woff];
        half d0 = wd0[soff], d1 = wd1[soff];
        nc_q8_nosmem_mma8(qu0, d0, Xm, mc0);
        nc_q8_nosmem_mma8(qu1, d1, Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0 * 4 + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0 * 4 + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1 * 4 + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1 * 4 + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        uint row = (sg == 0u) ? row0 : row1;
        uint base = sg * 256u + lane * 2u;
        float s0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float s1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + fc, tb = ta + 1u;
        if (row < N) {
            if (ta < T) Y[ulong(ta) * N + row] = s0;
            if (tb < T) Y[ulong(tb) * N + row] = s1;
        }
    }
}

kernel void nc_matvec_q4s_regmma_s4_1t(
    constant uint *cfg [[buffer(0)]],
    device const uint2 *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 8u + fr;
    uint i0 = min(row0, N - 1u);
    device const uint2 *wq0 = W_qs + ulong(i0) * ng * 4u;
    device const half2 *ws0 = W_sb + ulong(i0) * ng;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < ng; g += 4u) {
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q4s_nosmem_mma8(wq0[g * 4u + cc], ws0[g], Xm, mc);
    }
    threadgroup float red[4 * 64];
    red[sg * 64u + lane * 2u + 0u] = mc.thread_elements()[0];
    red[sg * 64u + lane * 2u + 1u] = mc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && row0 < N) {
        float s0 = red[lane * 2u] + red[64u + lane * 2u] + red[128u + lane * 2u] + red[192u + lane * 2u];
        float s1 = red[lane * 2u + 1u] + red[64u + lane * 2u + 1u] + red[128u + lane * 2u + 1u] + red[192u + lane * 2u + 1u];
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + fc, tb = ta + 1u;
        if (ta < T) Y[ulong(ta) * N + row0] = s0;
        if (tb < T) Y[ulong(tb) * N + row0] = s1;
    }
}

kernel void nc_matvec_q4s_regmma_s4_2t(
    constant uint *cfg [[buffer(0)]],
    device const uint2 *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 16u + fr, row1 = row0 + 8u;
    uint i0 = min(row0, N - 1u), i1 = min(row1, N - 1u);
    device const uint2 *wq0 = W_qs + ulong(i0) * ng * 4u, *wq1 = W_qs + ulong(i1) * ng * 4u;
    device const half2 *ws0 = W_sb + ulong(i0) * ng, *ws1 = W_sb + ulong(i1) * ng;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < ng; g += 4u) {
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        uint woff = g * 4u + cc;
        uint2 qu0 = wq0[woff], qu1 = wq1[woff];
        half2 sb0 = ws0[g], sb1 = ws1[g];
        nc_q4s_nosmem_mma8(qu0, sb0, Xm, mc0);
        nc_q4s_nosmem_mma8(qu1, sb1, Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0 * 4 + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0 * 4 + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1 * 4 + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1 * 4 + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        uint row = (sg == 0u) ? row0 : row1;
        uint base = sg * 256u + lane * 2u;
        float s0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float s1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + fc, tb = ta + 1u;
        if (row < N) {
            if (ta < T) Y[ulong(ta) * N + row] = s0;
            if (tb < T) Y[ulong(tb) * N + row] = s1;
        }
    }
}

kernel void nc_matvec_q4s_regmma_s8_1t(
    constant uint *cfg [[buffer(0)]],
    device const uint2 *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 8u + fr;
    uint i0 = min(row0, N - 1u);
    device const uint2 *wq0 = W_qs + ulong(i0) * ng * 4u;
    device const half2 *ws0 = W_sb + ulong(i0) * ng;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < ng; g += 8u) {
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q4s_nosmem_mma8(wq0[g * 4u + cc], ws0[g], Xm, mc);
    }
    threadgroup float red[8 * 64];
    red[sg * 64u + lane * 2u + 0u] = mc.thread_elements()[0];
    red[sg * 64u + lane * 2u + 1u] = mc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && row0 < N) {
        uint idx = lane * 2u;
        float s0 = red[idx] + red[64u + idx] + red[128u + idx] + red[192u + idx]
                 + red[256u + idx] + red[320u + idx] + red[384u + idx] + red[448u + idx];
        float s1 = red[idx + 1u] + red[65u + idx] + red[129u + idx] + red[193u + idx]
                 + red[257u + idx] + red[321u + idx] + red[385u + idx] + red[449u + idx];
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + fc, tb = ta + 1u;
        if (ta < T) Y[ulong(ta) * N + row0] = s0;
        if (tb < T) Y[ulong(tb) * N + row0] = s1;
    }
}

kernel void nc_matvec_q8_regmma_s4_2t_pipe(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5u, ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 16u + fr, row1 = row0 + 8u;
    uint i0 = min(row0, N - 1u), i1 = min(row1, N - 1u);
    device const uint4 *wq0 = W_qs + ulong(i0) * ng * 4u, *wq1 = W_qs + ulong(i1) * ng * 4u;
    device const half *wd0 = W_sc + ulong(i0) * nb, *wd1 = W_sc + ulong(i1) * nb;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint g_per = ng >> 2u;
    uint g0 = sg * g_per;
    uint g1 = (sg == 3u) ? ng : (g0 + g_per);
    uint g = g0;
    for (; g + 1u < g1; g += 2u) {
        uint woff0 = g * 4u + cc, soff0 = g * 2u + (cc >> 1u);
        uint woff1 = (g + 1u) * 4u + cc, soff1 = (g + 1u) * 2u + (cc >> 1u);
        uint4 qa0 = wq0[woff0], qb0 = wq1[woff0];
        uint4 qa1 = wq0[woff1], qb1 = wq1[woff1];
        half da0 = wd0[soff0], db0 = wd1[soff0];
        half da1 = wd0[soff1], db1 = wd1[soff1];
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qa0, da0, Xm, mc0);
        nc_q8_nosmem_mma8(qb0, db0, Xm, mc1);
        nc_load_xm_k64(X, K, T, t0, (g + 1u) * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qa1, da1, Xm, mc0);
        nc_q8_nosmem_mma8(qb1, db1, Xm, mc1);
    }
    if (g < g1) {
        uint woff = g * 4u + cc, soff = g * 2u + (cc >> 1u);
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(wq0[woff], wd0[soff], Xm, mc0);
        nc_q8_nosmem_mma8(wq1[woff], wd1[soff], Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0 * 4 + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0 * 4 + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1 * 4 + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1 * 4 + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        uint row = (sg == 0u) ? row0 : row1;
        uint base = sg * 256u + lane * 2u;
        float s0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float s1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + fc, tb = ta + 1u;
        if (row < N) {
            if (ta < T) Y[ulong(ta) * N + row] = s0;
            if (tb < T) Y[ulong(tb) * N + row] = s1;
        }
    }
}

kernel void nc_matvec_q8_idx_1r(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float4 *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    device const int *row_idx [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2];
    uint nb = K >> 5u, n16 = K >> 4u;
    uint row = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (row >= N || tok >= T) return;
    uint srow = uint(row_idx[row]);
    device const uint4 *q0 = W_qs + ulong(srow) * n16;
    device const half *s0 = W_sc + ulong(srow) * nb;
    device const float4 *xp = X + ulong(tok) * (K >> 2u);
    float a0 = 0.0f;
    for (uint i = lane; i < n16; i += 32u) {
        uint x4 = i * 4u;
        a0 += nc_q8_dot16(q0[i], xp[x4], xp[x4 + 1u], xp[x4 + 2u], xp[x4 + 3u]) * float(s0[i >> 1u]);
    }
    a0 = simd_sum(a0);
    if (lane == 0) {
        Y[ulong(tok) * N + row] = a0;
    }
}

kernel void nc_matvec_q8_regmma_idx(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    device const int *row_idx [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2];
    uint nb = K >> 5u, ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 16u + fr, row1 = row0 + 8u;
    uint i0 = min(row0, N - 1u), i1 = min(row1, N - 1u);
    uint r0 = uint(row_idx[i0]), r1 = uint(row_idx[i1]);
    device const uint4 *wq0 = W_qs + ulong(r0) * ng * 4u, *wq1 = W_qs + ulong(r1) * ng * 4u;
    device const half *wd0 = W_sc + ulong(r0) * nb, *wd1 = W_sc + ulong(r1) * nb;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint g_per = ng >> 2u;
    uint g0 = sg * g_per;
    uint g1 = (sg == 3u) ? ng : (g0 + g_per);
    uint g = g0;
    for (; g + 1u < g1; g += 2u) {
        uint woff0 = g * 4u + cc, soff0 = g * 2u + (cc >> 1u);
        uint woff1 = (g + 1u) * 4u + cc, soff1 = (g + 1u) * 2u + (cc >> 1u);
        uint4 qa0 = wq0[woff0], qb0 = wq1[woff0];
        uint4 qa1 = wq0[woff1], qb1 = wq1[woff1];
        half da0 = wd0[soff0], db0 = wd1[soff0];
        half da1 = wd0[soff1], db1 = wd1[soff1];
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qa0, da0, Xm, mc0);
        nc_q8_nosmem_mma8(qb0, db0, Xm, mc1);
        nc_load_xm_k64(X, K, T, t0, (g + 1u) * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qa1, da1, Xm, mc0);
        nc_q8_nosmem_mma8(qb1, db1, Xm, mc1);
    }
    if (g < g1) {
        uint woff = g * 4u + cc, soff = g * 2u + (cc >> 1u);
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(wq0[woff], wd0[soff], Xm, mc0);
        nc_q8_nosmem_mma8(wq1[woff], wd1[soff], Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0 * 4 + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0 * 4 + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1 * 4 + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1 * 4 + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        uint row = (sg == 0u) ? row0 : row1;
        uint base = sg * 256u + lane * 2u;
        float s0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float s1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        uint ta = t0 + fc, tb = ta + 1u;
        if (row < N) {
            if (ta < T) Y[ulong(ta) * N + row] = s0;
            if (tb < T) Y[ulong(tb) * N + row] = s1;
        }
    }
}

kernel void nc_matvec_q8_regmma_s4_2t_t16(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5u, ng = K >> 6u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 16u + fr, row1 = row0 + 8u;
    uint i0 = min(row0, N - 1u), i1 = min(row1, N - 1u);
    device const uint4 *wq0 = W_qs + ulong(i0) * ng * 4u, *wq1 = W_qs + ulong(i1) * ng * 4u;
    device const half *wd0 = W_sc + ulong(i0) * nb, *wd1 = W_sc + ulong(i1) * nb;
    simdgroup_float8x8 mc0a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc0b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint g_per = ng >> 2u;
    uint g0 = sg * g_per;
    uint g1 = (sg == 3u) ? ng : (g0 + g_per);
    for (uint g = g0; g < g1; ++g) {
        uint woff = g * 4u + cc, soff = g * 2u + (cc >> 1u);
        uint4 qu0 = wq0[woff], qu1 = wq1[woff];
        half d0 = wd0[soff], d1 = wd1[soff];
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, 0u, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qu0, d0, Xm, mc0a);
        nc_q8_nosmem_mma8(qu1, d1, Xm, mc1a);
        nc_load_xm_k64(X, K, T, 8u, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qu0, d0, Xm, mc0b);
        nc_q8_nosmem_mma8(qu1, d1, Xm, mc1b);
    }
    threadgroup float red[4 * 4 * 64];
    red[(0u * 4u + sg) * 64u + lane * 2u + 0u] = mc0a.thread_elements()[0];
    red[(0u * 4u + sg) * 64u + lane * 2u + 1u] = mc0a.thread_elements()[1];
    red[(1u * 4u + sg) * 64u + lane * 2u + 0u] = mc1a.thread_elements()[0];
    red[(1u * 4u + sg) * 64u + lane * 2u + 1u] = mc1a.thread_elements()[1];
    red[(2u * 4u + sg) * 64u + lane * 2u + 0u] = mc0b.thread_elements()[0];
    red[(2u * 4u + sg) * 64u + lane * 2u + 1u] = mc0b.thread_elements()[1];
    red[(3u * 4u + sg) * 64u + lane * 2u + 0u] = mc1b.thread_elements()[0];
    red[(3u * 4u + sg) * 64u + lane * 2u + 1u] = mc1b.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = ((sg & 1u) == 0u) ? row0 : row1;
    uint t0 = (sg >> 1u) * 8u;
    uint base = sg * 256u + lane * 2u;
    float s0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
    float s1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
    if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
    uint ta = t0 + fc, tb = ta + 1u;
    if (row < N) {
        if (ta < T) Y[ulong(ta) * N + row] = s0;
        if (tb < T) Y[ulong(tb) * N + row] = s1;
    }
}

kernel void nc_matvec_q8_regmma_s8_1t(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5u, ng = K >> 6u, t0 = tgpig.y * 8u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 8u + fr;
    uint i0 = min(row0, N - 1u);
    device const uint4 *wq0 = W_qs + ulong(i0) * ng * 4u;
    device const half *wd0 = W_sc + ulong(i0) * nb;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < ng; g += 8u) {
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(wq0[g * 4u + cc], wd0[g * 2u + (cc >> 1u)], Xm, mc);
    }
    threadgroup float red[8 * 64];
    red[sg * 64u + lane * 2u + 0u] = mc.thread_elements()[0];
    red[sg * 64u + lane * 2u + 1u] = mc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && row0 < N) {
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            s0 += red[k * 64u + lane * 2u];
            s1 += red[k * 64u + lane * 2u + 1u];
        }
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + fc, tb = ta + 1u;
        if (ta < T) Y[ulong(ta) * N + row0] = s0;
        if (tb < T) Y[ulong(tb) * N + row0] = s1;
    }
}

kernel void nc_matvec_q8_regmma_s8_1t_t16(
    constant uint *cfg [[buffer(0)]],
    device const uint4 *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 5u, ng = K >> 6u, t0 = tgpig.y * 16u;
    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u;
    uint row0 = tgpig.x * 8u + fr;
    uint i0 = min(row0, N - 1u);
    device const uint4 *wq0 = W_qs + ulong(i0) * ng * 4u;
    device const half *wd0 = W_sc + ulong(i0) * nb;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sg; g < ng; g += 8u) {
        uint4 qu = wq0[g * 4u + cc];
        half d = wd0[g * 2u + (cc >> 1u)];
        simdgroup_half8x8 Xm[8];
        nc_load_xm_k64(X, K, T, t0, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qu, d, Xm, mc0);
        nc_load_xm_k64(X, K, T, t0 + 8u, g * 64u, fr, fc, Xm);
        nc_q8_nosmem_mma8(qu, d, Xm, mc1);
    }
    threadgroup float red[2 * 8 * 64];
    red[(0 * 8 + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0 * 8 + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1 * 8 + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1 * 8 + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u && row0 < N) {
        uint base = sg * 512u + lane * 2u;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            s0 += red[base + k * 64u];
            s1 += red[base + k * 64u + 1u];
        }
        if (act == 1u) { s0 = nc_clamped_relu2(s0); s1 = nc_clamped_relu2(s1); }
        uint ta = t0 + sg * 8u + fc, tb = ta + 1u;
        if (ta < T) Y[ulong(ta) * N + row0] = s0;
        if (tb < T) Y[ulong(tb) * N + row0] = s1;
    }
}

kernel void nc_matvec_q4a_1r(
    constant uint *cfg [[buffer(0)]],
    device const nc_block_q4a *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 6;
    uint row = tgpig.x * 4 + sg;
    uint tok = tgpig.y;
    if (row >= N || tok >= T) return;
    device const nc_block_q4a *w0 = W + ulong(row) * nb;
    device const float *xp = X + ulong(tok) * K;

    float a0 = 0.0f;
    uint b_idx = lane >> 3;
    uint p_off = (lane & 7u) * 4;
    for (uint b = b_idx; b < nb; b += 4) {
        device const float *xb = xp + b * 64 + p_off * 2;
        float4 x0 = *(device const float4 *)(xb);
        float4 x1 = *(device const float4 *)(xb + 4);
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        device const nc_block_q4a &blk = w0[b];
        uchar4 q = *(device const uchar4 *)(blk.qs + p_off);
        float d = float(q.x & 15u) * x0.x + float(q.x >> 4) * x0.y
                + float(q.y & 15u) * x0.z + float(q.y >> 4) * x0.w
                + float(q.z & 15u) * x1.x + float(q.z >> 4) * x1.y
                + float(q.w & 15u) * x1.z + float(q.w >> 4) * x1.w;
        a0 += d * float(blk.scale) + sx * float(blk.bias);
    }
    a0 = simd_sum(a0);
    if (lane == 0) {
        if (act == 1) a0 = nc_clamped_relu2(a0);
        Y[ulong(tok) * N + row] = a0;
    }
}

kernel void nc_matvec_q4a(
    constant uint *cfg [[buffer(0)]],
    device const nc_block_q4a *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint nb = K >> 6;
    uint row0 = (tgpig.x * 4 + sg) * 2;
    uint tok = tgpig.y;
    if (row0 >= N || tok >= T) return;
    bool has1 = (row0 + 1 < N);
    device const nc_block_q4a *w0 = W + ulong(row0) * nb;
    device const nc_block_q4a *w1 = has1 ? (w0 + nb) : w0;
    device const float *xp = X + ulong(tok) * K;

    float a0 = 0.0f, a1 = 0.0f;
    uint b_idx = lane >> 3;
    uint p_off = (lane & 7u) * 4;
    for (uint b = b_idx; b < nb; b += 4) {
        device const float *xb = xp + b * 64 + p_off * 2;
        float4 x0 = *(device const float4 *)(xb);
        float4 x1 = *(device const float4 *)(xb + 4);
        float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        {
            device const nc_block_q4a &blk = w0[b];
            uchar4 q = *(device const uchar4 *)(blk.qs + p_off);
            float d = float(q.x & 15u) * x0.x + float(q.x >> 4) * x0.y
                    + float(q.y & 15u) * x0.z + float(q.y >> 4) * x0.w
                    + float(q.z & 15u) * x1.x + float(q.z >> 4) * x1.y
                    + float(q.w & 15u) * x1.z + float(q.w >> 4) * x1.w;
            a0 += d * float(blk.scale) + sx * float(blk.bias);
        }
        if (has1) {
            device const nc_block_q4a &blk = w1[b];
            uchar4 q = *(device const uchar4 *)(blk.qs + p_off);
            float d = float(q.x & 15u) * x0.x + float(q.x >> 4) * x0.y
                    + float(q.y & 15u) * x0.z + float(q.y >> 4) * x0.w
                    + float(q.z & 15u) * x1.x + float(q.z >> 4) * x1.y
                    + float(q.w & 15u) * x1.z + float(q.w >> 4) * x1.w;
            a1 += d * float(blk.scale) + sx * float(blk.bias);
        }
    }
    a0 = simd_sum(a0);
    if (has1) a1 = simd_sum(a1);
    if (lane == 0) {
        if (act == 1) { a0 = nc_clamped_relu2(a0); if (has1) a1 = nc_clamped_relu2(a1); }
        Y[ulong(tok) * N + row0] = a0;
        if (has1) Y[ulong(tok) * N + row0 + 1] = a1;
    }
}

kernel void nc_gemm_bf16(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2], act = cfg[3];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64 * 32;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
    threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
    for (uint b = 0; b < nb; ++b) {
        device const packed_ushort4 *wp = (device const packed_ushort4 *)(W + ulong(row_g) * K + b * 32 + hi_w * 16);
        half4 v0 = half4(float4(as_type<bfloat4>(ushort4(wp[0]))));
        half4 v1 = half4(float4(as_type<bfloat4>(ushort4(wp[1]))));
        half4 v2 = half4(float4(as_type<bfloat4>(ushort4(wp[2]))));
        half4 v3 = half4(float4(as_type<bfloat4>(ushort4(wp[3]))));

        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = v0; sa_base[1] = v1;
        sa_base[128] = v2; sa_base[129] = v3;
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 8 * 64;
        }
    }
    if (act == 0 && m0 + 64 <= M && n0 + 64 <= N) {
        device float *C = Y + ulong(m0 + sgr * 32) * N + (n0 + sgc * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], C + ulong(j * 8) * N + i * 8, N, 0, false);
        }
    } else {
        threadgroup float *sc = smem;
        for (uint half_m = 0; half_m < 2; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32;
            for (uint idx = tid; idx < 32 * 64; idx += 128) {
                uint lm = idx >> 6, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (act == 1) v = nc_clamped_relu2(v);
                    Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void nc_gemm_q8(
    constant uint *cfg [[buffer(0)]],
    device const char *W_qs [[buffer(1)]],
    device const half *W_sc [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2], act = cfg[3];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64 * 32;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
    threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
    for (uint b = 0; b < nb; ++b) {
        half d = W_sc[ulong(row_g) * nb + b];
        uint4 qu = *(device const uint4 *)(W_qs + ulong(row_g) * K + b * 32 + hi_w * 16);
        half4 v0 = half4(as_type<char4>(qu.x)) * d;
        half4 v1 = half4(as_type<char4>(qu.y)) * d;
        half4 v2 = half4(as_type<char4>(qu.z)) * d;
        half4 v3 = half4(as_type<char4>(qu.w)) * d;
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = v0; sa_base[1] = v1;
        sa_base[128] = v2; sa_base[129] = v3;
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 8 * 64;
        }
    }
    if (act == 0 && m0 + 64 <= M && n0 + 64 <= N) {
        device float *C = Y + ulong(m0 + sgr * 32) * N + (n0 + sgc * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], C + ulong(j * 8) * N + i * 8, N, 0, false);
        }
    } else {
        threadgroup float *sc = smem;
        for (uint half_m = 0; half_m < 2; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32;
            for (uint idx = tid; idx < 32 * 64; idx += 128) {
                uint lm = idx >> 6, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (act == 1) v = nc_clamped_relu2(v);
                    Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void nc_gemm_q4s(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W_qs [[buffer(1)]],
    device const half2 *W_sb [[buffer(2)]],
    device const float *X [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2], act = cfg[3];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint nb = K >> 5;
    uint ng = K >> 6;
    uint K2 = K >> 1;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64 * 32;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
    threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
    for (uint b = 0; b < nb; ++b) {
        half2 hsb = W_sb[ulong(row_g) * ng + (b >> 1u)];
        half d = hsb.x, mn = hsb.y;
        uint2 qu = *(device const uint2 *)(W_qs + ulong(row_g) * K2 + b * 16 + hi_w * 8);
        half4 v0 = half4(qu.x & 15u, (qu.x >> 4u) & 15u, (qu.x >> 8u) & 15u, (qu.x >> 12u) & 15u) * d + mn;
        half4 v1 = half4((qu.x >> 16u) & 15u, (qu.x >> 20u) & 15u, (qu.x >> 24u) & 15u, (qu.x >> 28u) & 15u) * d + mn;
        half4 v2 = half4(qu.y & 15u, (qu.y >> 4u) & 15u, (qu.y >> 8u) & 15u, (qu.y >> 12u) & 15u) * d + mn;
        half4 v3 = half4((qu.y >> 16u) & 15u, (qu.y >> 20u) & 15u, (qu.y >> 24u) & 15u, (qu.y >> 28u) & 15u) * d + mn;
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = v0; sa_base[1] = v1;
        sa_base[128] = v2; sa_base[129] = v3;
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 8 * 64;
        }
    }
    if (act == 0 && m0 + 64 <= M && n0 + 64 <= N) {
        device float *C = Y + ulong(m0 + sgr * 32) * N + (n0 + sgc * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], C + ulong(j * 8) * N + i * 8, N, 0, false);
        }
    } else {
        threadgroup float *sc = smem;
        for (uint half_m = 0; half_m < 2; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32;
            for (uint idx = tid; idx < 32 * 64; idx += 128) {
                uint lm = idx >> 6, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (act == 1) v = nc_clamped_relu2(v);
                    Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void nc_gemm_q4a(
    constant uint *cfg [[buffer(0)]],
    device const nc_block_q4a *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2], act = cfg[3];
    uint nb = K >> 5;
    uint nb64 = K >> 6;
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64 * 32;
    for (uint b = 0; b < nb; ++b) {
        device const nc_block_q4a &blk = W[ulong(row_g) * nb64 + (b >> 1)];
        half sc = blk.scale, bi = blk.bias;
        uint byte_off = (b & 1u) * 16 + (h_w >> 1);
        half wv[16];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uchar q = blk.qs[byte_off + i];
            wv[2 * i]     = half(q & 15u) * sc + bi;
            wv[2 * i + 1] = half(q >> 4)  * sc + bi;
        }
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 8 * 64;
        }
    }
    if (act == 0 && m0 + 64 <= M && n0 + 64 <= N) {
        device float *C = Y + ulong(m0 + sgr * 32) * N + (n0 + sgc * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], C + ulong(j * 8) * N + i * 8, N, 0, false);
        }
    } else {
        threadgroup float *sc = smem;
        for (uint half_m = 0; half_m < 2; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32;
            for (uint idx = tid; idx < 32 * 64; idx += 128) {
                uint lm = idx >> 6, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (act == 1) v = nc_clamped_relu2(v);
                    Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void nc_gdp_conv_silu(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    device const ushort *qw [[buffer(3)]],
    device const ushort *kw [[buffer(4)]],
    device const ushort *vw [[buffer(5)]],
    device float *qkv_out [[buffer(6)]],
    uint cid [[thread_position_in_grid]])
{
    uint T = cfg[0], stride = cfg[1];
    uint total_c = 16896;
    if (cid >= total_c) return;
    float w0, w1, w2, w3;
    if (cid < 3072) {
        device const ushort *wp = qw + cid * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else if (cid < 12288) {
        device const ushort *wp = kw + (cid - 3072) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else {
        device const ushort *wp = vw + (cid - 12288) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    }
    device float *st = conv_state + cid * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (uint t = 0; t < T; ++t) {
        float x = qkv_in[ulong(t) * stride + cid];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[ulong(t) * total_c + cid] = nc_silu(y);
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

kernel void nc_gdp_conv_silu_spec(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    device const ushort *qw [[buffer(3)]],
    device const ushort *kw [[buffer(4)]],
    device const ushort *vw [[buffer(5)]],
    device float *qkv_out [[buffer(6)]],
    device float *spec_conv [[buffer(7)]],
    uint cid [[thread_position_in_grid]])
{
    uint T = cfg[0], stride = cfg[1];
    uint total_c = 16896;
    if (cid >= total_c) return;
    float w0, w1, w2, w3;
    if (cid < 3072) {
        device const ushort *wp = qw + cid * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else if (cid < 12288) {
        device const ushort *wp = kw + (cid - 3072) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else {
        device const ushort *wp = vw + (cid - 12288) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    }
    device float *st = conv_state + cid * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (uint t = 0; t < T; ++t) {
        float x = qkv_in[ulong(t) * stride + cid];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[ulong(t) * total_c + cid] = nc_silu(y);
        s0 = s1; s1 = s2; s2 = x;
        if (t + 1 < T) {
            device float *sp = spec_conv + (ulong(t) * total_c + cid) * 3;
            sp[0] = s0; sp[1] = s1; sp[2] = s2;
        }
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

kernel void nc_gdp_recurrence(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const float *db [[buffer(2)]],
    device const ushort *A_log_w [[buffer(3)]],
    device const ushort *dt_bias_w [[buffer(4)]],
    device float *S_buf [[buffer(5)]],
    device float *O_buf [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0];
    uint v_row = tgpig.x * 4 + sg;
    uint h = tgpig.y;
    if (v_row >= 64 || h >= 24) return;

    float a_exp = exp(bf16_to_f32(A_log_w[h]));
    float dt_b = bf16_to_f32(dt_bias_w[h]);
    device float *Sp = S_buf + (ulong(h) * 64 + v_row) * 128 + lane * 4;
    float4 s = *(device const float4 *)Sp;

    for (uint t = 0; t < T; ++t) {
        device const float *qkv_t = qkv + ulong(t) * 16896;
        device const float *db_t = db + ulong(t) * 96;
        float g = -a_exp * nc_softplus(db_t[h] + dt_b);
        s *= exp(g);

        for (uint r = 0; r < 3; ++r) {
            device const float *kp = qkv_t + 3072 + (h * 3 + r) * 128 + lane * 4;
            float4 kv = *(device const float4 *)kp;
            float kn2 = simd_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            kv *= rsqrt(kn2 + 1e-6f);
            float v_pred = simd_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
            float v_val = qkv_t[12288 + (h * 3 + r) * 64 + v_row];
            float beta = nc_sigmoid(db_t[24 + h * 3 + r]);
            float delta = (v_val - v_pred) * beta;
            s += delta * kv;
        }

        device const float *qp = qkv_t + h * 128 + lane * 4;
        float4 qv = *(device const float4 *)qp;
        float qn2 = simd_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        qv *= rsqrt(qn2 + 1e-6f) * 0.08838834764831845f;
        float o = simd_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) {
            O_buf[ulong(t) * 1536 + h * 64 + v_row] = o;
        }
    }
    *(device float4 *)Sp = s;
}

kernel void nc_gdp_recurrence_spec(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const float *db [[buffer(2)]],
    device const ushort *A_log_w [[buffer(3)]],
    device const ushort *dt_bias_w [[buffer(4)]],
    device float *S_buf [[buffer(5)]],
    device float *O_buf [[buffer(6)]],
    device float *spec_S [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0];
    uint v_row = tgpig.x * 4 + sg;
    uint h = tgpig.y;
    if (v_row >= 64 || h >= 24) return;

    float a_exp = exp(bf16_to_f32(A_log_w[h]));
    float dt_b = bf16_to_f32(dt_bias_w[h]);
    ulong s_off = (ulong(h) * 64 + v_row) * 128 + lane * 4;
    device float *Sp = S_buf + s_off;
    float4 s = *(device const float4 *)Sp;

    for (uint t = 0; t < T; ++t) {
        device const float *qkv_t = qkv + ulong(t) * 16896;
        device const float *db_t = db + ulong(t) * 96;
        float g = -a_exp * nc_softplus(db_t[h] + dt_b);
        s *= exp(g);

        for (uint r = 0; r < 3; ++r) {
            device const float *kp = qkv_t + 3072 + (h * 3 + r) * 128 + lane * 4;
            float4 kv = *(device const float4 *)kp;
            float kn2 = simd_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            kv *= rsqrt(kn2 + 1e-6f);
            float v_pred = simd_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
            float v_val = qkv_t[12288 + (h * 3 + r) * 64 + v_row];
            float beta = nc_sigmoid(db_t[24 + h * 3 + r]);
            float delta = (v_val - v_pred) * beta;
            s += delta * kv;
        }

        device const float *qp = qkv_t + h * 128 + lane * 4;
        float4 qv = *(device const float4 *)qp;
        float qn2 = simd_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        qv *= rsqrt(qn2 + 1e-6f) * 0.08838834764831845f;
        float o = simd_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) {
            O_buf[ulong(t) * 1536 + h * 64 + v_row] = o;
        }
        if (t + 1 < T) {
            *(device float4 *)(spec_S + ulong(t) * (24 * 64 * 128) + s_off) = s;
        }
    }
    *(device float4 *)Sp = s;
}

kernel void nc_gdp_conv_silu_tree(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    device const ushort *qw [[buffer(3)]],
    device const ushort *kw [[buffer(4)]],
    device const ushort *vw [[buffer(5)]],
    device float *qkv_out [[buffer(6)]],
    device float *spec_conv [[buffer(7)]],
    constant int *tmeta [[buffer(8)]],
    uint cid [[thread_position_in_grid]])
{
    uint T = cfg[0], stride = cfg[1];
    uint total_c = 16896;
    if (cid >= total_c) return;
    float w0, w1, w2, w3;
    if (cid < 3072) {
        device const ushort *wp = qw + cid * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else if (cid < 12288) {
        device const ushort *wp = kw + (cid - 3072) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else {
        device const ushort *wp = vw + (cid - 12288) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    }
    device float *st = conv_state + cid * 3;
    float3 cur = float3(st[0], st[1], st[2]);
    float3 bp0 = cur, bp1 = cur, bp2 = cur, bp3 = cur;
    for (uint t = 0; t < T; ++t) {
        if (t > 0) {
            int p = tmeta[t];
            if (p != int(t) - 1) {
                int sl = tmeta[16 + t];
                if (sl == 0) cur = bp0;
                else if (sl == 1) cur = bp1;
                else if (sl == 2) cur = bp2;
                else if (sl == 3) cur = bp3;
                else {
                    device const float *sp = spec_conv + (ulong(p) * total_c + cid) * 3;
                    cur = float3(sp[0], sp[1], sp[2]);
                }
            }
        }
        float x = qkv_in[ulong(t) * stride + cid];
        float y = w0 * cur.x + w1 * cur.y + w2 * cur.z + w3 * x;
        qkv_out[ulong(t) * total_c + cid] = nc_silu(y);
        cur = float3(cur.y, cur.z, x);
        int sv = tmeta[8 + t];
        if (sv == 0) bp0 = cur;
        else if (sv == 1) bp1 = cur;
        else if (sv == 2) bp2 = cur;
        else if (sv == 3) bp3 = cur;
        if (t + 1 < T) {
            device float *sp = spec_conv + (ulong(t) * total_c + cid) * 3;
            sp[0] = cur.x; sp[1] = cur.y; sp[2] = cur.z;
        }
    }
    st[0] = cur.x; st[1] = cur.y; st[2] = cur.z;
}

kernel void nc_gdp_recurrence_tree(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const float *db [[buffer(2)]],
    device const ushort *A_log_w [[buffer(3)]],
    device const ushort *dt_bias_w [[buffer(4)]],
    device float *S_buf [[buffer(5)]],
    device float *O_buf [[buffer(6)]],
    device float *spec_S [[buffer(7)]],
    constant int *tmeta [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0];
    uint v_row = tgpig.x * 4 + sg;
    uint h = tgpig.y;
    if (v_row >= 64 || h >= 24) return;

    float a_exp = exp(bf16_to_f32(A_log_w[h]));
    float dt_b = bf16_to_f32(dt_bias_w[h]);
    ulong s_off = (ulong(h) * 64 + v_row) * 128 + lane * 4;
    device float *Sp = S_buf + s_off;
    float4 s = *(device const float4 *)Sp;
    float4 bp0 = s, bp1 = s, bp2 = s, bp3 = s;

    for (uint t = 0; t < T; ++t) {
        if (t > 0) {
            int p = tmeta[t];
            if (p != int(t) - 1) {
                int sl = tmeta[16 + t];
                if (sl == 0) s = bp0;
                else if (sl == 1) s = bp1;
                else if (sl == 2) s = bp2;
                else if (sl == 3) s = bp3;
                else s = *(device const float4 *)(spec_S + ulong(p) * (24 * 64 * 128) + s_off);
            }
        }
        device const float *qkv_t = qkv + ulong(t) * 16896;
        device const float *db_t = db + ulong(t) * 96;
        float g = -a_exp * nc_softplus(db_t[h] + dt_b);
        s *= exp(g);

        for (uint r = 0; r < 3; ++r) {
            device const float *kp = qkv_t + 3072 + (h * 3 + r) * 128 + lane * 4;
            float4 kv = *(device const float4 *)kp;
            float kn2 = simd_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            kv *= rsqrt(kn2 + 1e-6f);
            float v_pred = simd_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
            float v_val = qkv_t[12288 + (h * 3 + r) * 64 + v_row];
            float beta = nc_sigmoid(db_t[24 + h * 3 + r]);
            float delta = (v_val - v_pred) * beta;
            s += delta * kv;
        }

        device const float *qp = qkv_t + h * 128 + lane * 4;
        float4 qv = *(device const float4 *)qp;
        float qn2 = simd_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        qv *= rsqrt(qn2 + 1e-6f) * 0.08838834764831845f;
        float o = simd_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) {
            O_buf[ulong(t) * 1536 + h * 64 + v_row] = o;
        }
        int sv = tmeta[8 + t];
        if (sv == 0) bp0 = s;
        else if (sv == 1) bp1 = s;
        else if (sv == 2) bp2 = s;
        else if (sv == 3) bp3 = s;
        if (t + 1 < T) {
            *(device float4 *)(spec_S + ulong(t) * (24 * 64 * 128) + s_off) = s;
        }
    }
    *(device float4 *)Sp = s;
}

kernel void nc_gdp_o_norm(
    constant uint *cfg [[buffer(0)]],
    device const float *O_in [[buffer(1)]],
    device const float *qkv_gate [[buffer(2)]],
    device const ushort *o_norm_w [[buffer(3)]],
    device float *O_out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint stride = cfg[0];
    uint h = tgpig.x;
    uint t = tgpig.y;
    uint base = h * 64;
    device const float *op = O_in + ulong(t) * 1536 + base;
    device const float *gp = qkv_gate + ulong(t) * stride + 16896 + base;
    device const ushort *wp = o_norm_w + base;
    device float *dst = O_out + ulong(t) * 1536 + base;

    uint i0 = lane * 2;
    uint i1 = i0 + 1;
    float x0 = op[i0] * nc_silu(gp[i0]);
    float x1 = op[i1] * nc_silu(gp[i1]);
    float ss = simd_sum(x0 * x0 + x1 * x1);
    float inv = rsqrt(ss * 0.015625f + 1e-5f);
    dst[i0] = x0 * inv * bf16_to_f32(wp[i0]);
    dst[i1] = x1 * inv * bf16_to_f32(wp[i1]);
}

kernel void nc_gdp_wdecay_gb(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const ushort *A_log_w [[buffer(3)]],
    device const ushort *dt_bias_w [[buffer(4)]],
    device float *GB [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], T = cfg[1];
    uint row = tgpig.x;
    uint t0 = tgpig.y * 8u;
    if (row >= 96u || t0 >= T) return;
    uint tn = min(8u, T - t0);
    uint n4 = K >> 2u;
    device const packed_ushort4 *wp = (device const packed_ushort4 *)(W + ulong(row) * K);
    device const float *xb = X + ulong(t0) * K;
    if (tn == 1u) {
        device const float4 *xp = (device const float4 *)xb;
        float a0 = 0.0f;
        uint k4 = tid * 2u;
        for (; k4 + 1u < n4; k4 += 256u) {
            float4 w0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
            float4 w1 = float4(as_type<bfloat4>(ushort4(wp[k4 + 1u])));
            a0 += dot(w0, xp[k4]) + dot(w1, xp[k4 + 1u]);
        }
        if (k4 < n4) {
            float4 w0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
            a0 += dot(w0, xp[k4]);
        }
        a0 = simd_sum(a0);
        threadgroup float sm1[4];
        if (lane == 0u) sm1[sg] = a0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float val = sm1[0] + sm1[1] + sm1[2] + sm1[3];
            if (row < 24u) {
                float a_exp = exp(bf16_to_f32(A_log_w[row]));
                float dt_b = bf16_to_f32(dt_bias_w[row]);
                GB[ulong(t0) * 96u + row] = exp(-a_exp * nc_softplus(val + dt_b));
            } else {
                GB[ulong(t0) * 96u + row] = nc_sigmoid(val);
            }
        }
        return;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint k4 = tid * 2u;
    for (; k4 + 1u < n4; k4 += 256u) {
        float4 w0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
        float4 w1 = float4(as_type<bfloat4>(ushort4(wp[k4 + 1u])));
        uint k = k4 * 4u;
        { device const float4 *xp = (device const float4 *)(xb + k); a0 += dot(w0, xp[0]) + dot(w1, xp[1]); }
        { device const float4 *xp = (device const float4 *)(xb + ulong(1u) * K + k); a1 += dot(w0, xp[0]) + dot(w1, xp[1]); }
        if (tn > 2u) { device const float4 *xp = (device const float4 *)(xb + ulong(2u) * K + k); a2 += dot(w0, xp[0]) + dot(w1, xp[1]); }
        if (tn > 3u) { device const float4 *xp = (device const float4 *)(xb + ulong(3u) * K + k); a3 += dot(w0, xp[0]) + dot(w1, xp[1]); }
        if (tn > 4u) { device const float4 *xp = (device const float4 *)(xb + ulong(4u) * K + k); a4 += dot(w0, xp[0]) + dot(w1, xp[1]); }
        if (tn > 5u) { device const float4 *xp = (device const float4 *)(xb + ulong(5u) * K + k); a5 += dot(w0, xp[0]) + dot(w1, xp[1]); }
        if (tn > 6u) { device const float4 *xp = (device const float4 *)(xb + ulong(6u) * K + k); a6 += dot(w0, xp[0]) + dot(w1, xp[1]); }
        if (tn > 7u) { device const float4 *xp = (device const float4 *)(xb + ulong(7u) * K + k); a7 += dot(w0, xp[0]) + dot(w1, xp[1]); }
    }
    if (k4 < n4) {
        float4 w0 = float4(as_type<bfloat4>(ushort4(wp[k4])));
        uint k = k4 * 4u;
        a0 += dot(w0, *(device const float4 *)(xb + k));
        a1 += dot(w0, *(device const float4 *)(xb + ulong(1u) * K + k));
        if (tn > 2u) a2 += dot(w0, *(device const float4 *)(xb + ulong(2u) * K + k));
        if (tn > 3u) a3 += dot(w0, *(device const float4 *)(xb + ulong(3u) * K + k));
        if (tn > 4u) a4 += dot(w0, *(device const float4 *)(xb + ulong(4u) * K + k));
        if (tn > 5u) a5 += dot(w0, *(device const float4 *)(xb + ulong(5u) * K + k));
        if (tn > 6u) a6 += dot(w0, *(device const float4 *)(xb + ulong(6u) * K + k));
        if (tn > 7u) a7 += dot(w0, *(device const float4 *)(xb + ulong(7u) * K + k));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (tn > 2u) a2 = simd_sum(a2);
    if (tn > 3u) a3 = simd_sum(a3);
    if (tn > 4u) a4 = simd_sum(a4);
    if (tn > 5u) a5 = simd_sum(a5);
    if (tn > 6u) a6 = simd_sum(a6);
    if (tn > 7u) a7 = simd_sum(a7);
    threadgroup float sm[8][4];
    if (lane == 0u) {
        sm[0][sg] = a0; sm[1][sg] = a1; sm[2][sg] = a2; sm[3][sg] = a3;
        sm[4][sg] = a4; sm[5][sg] = a5; sm[6][sg] = a6; sm[7][sg] = a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < tn) {
        float val = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
        if (row < 24u) {
            float a_exp = exp(bf16_to_f32(A_log_w[row]));
            float dt_b = bf16_to_f32(dt_bias_w[row]);
            GB[ulong(t0 + tid) * 96u + row] = exp(-a_exp * nc_softplus(val + dt_b));
        } else {
            GB[ulong(t0 + tid) * 96u + row] = nc_sigmoid(val);
        }
    }
}

kernel void nc_gdp_wdecay_gb_gemm(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const ushort *A_log_w [[buffer(3)]],
    device const ushort *dt_bias_w [[buffer(4)]],
    device float *GB [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], M = cfg[1];
    uint n0 = tgpig.x * 32u, m0 = tgpig.y * 32u;
    uint nb = K >> 5u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    simdgroup_float8x8 mc[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 32];
    uint r = tid >> 2u, q4 = tid & 3u;
    uint row_g = min(n0 + r, 95u);
    uint tok_g = m0 + r;
    bool ok_t = (tok_g < M);
    for (uint b = 0; b < nb; ++b) {
        device const packed_ushort4 *wp = (device const packed_ushort4 *)(W + ulong(row_g) * K + b * 32u + q4 * 8u);
        half4 w0 = half4(float4(as_type<bfloat4>(ushort4(wp[0]))));
        half4 w1 = half4(float4(as_type<bfloat4>(ushort4(wp[1]))));
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (ok_t) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * K + b * 32u + q4 * 8u);
            x0 = half4(xp[0]); x1 = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ((threadgroup half4 *)(sa + r * 32u + q4 * 8u))[0] = w0;
        ((threadgroup half4 *)(sa + r * 32u + q4 * 8u))[1] = w1;
        ((threadgroup half4 *)(sb + r * 32u + q4 * 8u))[0] = x0;
        ((threadgroup half4 *)(sb + r * 32u + q4 * 8u))[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ik = 0; ik < 4u; ++ik) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (sgc * 16u + 0u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_load(ma1, sa + (sgc * 16u + 8u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_load(mb0, sb + (sgr * 16u + 0u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(mb1, sb + (sgr * 16u + 8u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_multiply_accumulate(mc[0], mb0, ma0, mc[0]);
            simdgroup_multiply_accumulate(mc[1], mb0, ma1, mc[1]);
            simdgroup_multiply_accumulate(mc[2], mb1, ma0, mc[2]);
            simdgroup_multiply_accumulate(mc[3], mb1, ma1, mc[3]);
        }
    }
    threadgroup float sc[32 * 32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(mc[0], sc + (sgr * 16u + 0u) * 32u + sgc * 16u + 0u, 32, 0, false);
    simdgroup_store(mc[1], sc + (sgr * 16u + 0u) * 32u + sgc * 16u + 8u, 32, 0, false);
    simdgroup_store(mc[2], sc + (sgr * 16u + 8u) * 32u + sgc * 16u + 0u, 32, 0, false);
    simdgroup_store(mc[3], sc + (sgr * 16u + 8u) * 32u + sgc * 16u + 8u, 32, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lm = idx >> 5u, ln = idx & 31u;
        uint gm = m0 + lm, gn = n0 + ln;
        if (gm < M && gn < 96u) {
            float val = sc[idx];
            if (gn < 24u) {
                float a_exp = exp(bf16_to_f32(A_log_w[gn]));
                float dt_b = bf16_to_f32(dt_bias_w[gn]);
                GB[ulong(gm) * 96u + gn] = exp(-a_exp * nc_softplus(val + dt_b));
            } else {
                GB[ulong(gm) * 96u + gn] = nc_sigmoid(val);
            }
        }
    }
}

kernel void nc_gdp_fused_1024(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_gate [[buffer(1)]],
    device const float *gb [[buffer(2)]],
    device float *conv_state [[buffer(3)]],
    device const ushort *qw [[buffer(4)]],
    device const ushort *kw [[buffer(5)]],
    device const ushort *vw [[buffer(6)]],
    device const ushort *o_norm_w [[buffer(7)]],
    device float *S_buf [[buffer(8)]],
    device float *O_out [[buffer(9)]],
    device const float *rep_rd [[buffer(10)]],
    device float *rep_wr [[buffer(11)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], n_rep = cfg[1], save_rep = cfg[2];
    uint h = tgpig;
    const uint REP_STRIDE = 30816u;
    threadgroup float sm_q[4][128];
    threadgroup float sm_k[4][3][128];
    threadgroup float sm_v[4][3][64];
    threadgroup float sm_o[16][64];

    uint v_base = sg * 2u;
    ulong s_off0 = (ulong(h) * 64u + v_base) * 128u + lane * 4u;
    ulong s_off1 = s_off0 + 128u;
    float4 s0 = *(device const float4 *)(S_buf + s_off0);
    float4 s1 = *(device const float4 *)(S_buf + s_off1);

    if (n_rep > 0u) {
        for (uint p = 0; p < n_rep; ++p) {
            device const float *rp = rep_rd + ulong(cfg[4u + p]) * REP_STRIDE;
            float g_exp = rp[h];
            s0 *= g_exp;
            s1 *= g_exp;
            #pragma unroll
            for (uint r = 0; r < 3u; ++r) {
                float4 kv = *(device const float4 *)(rp + 96u + (h * 3u + r) * 128u + lane * 4u);
                float beta = rp[24u + h * 3u + r];
                float2 vv = *(device const float2 *)(rp + 9312u + (h * 3u + r) * 64u + v_base);
                s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
                s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
            }
        }
        if (save_rep != 0u) {
            *(device float4 *)(S_buf + s_off0) = s0;
            *(device float4 *)(S_buf + s_off1) = s1;
        }
    }

    float4 w0 = float4(0.0f), w1 = float4(0.0f), w2 = float4(0.0f), w3 = float4(0.0f);
    float4 cs0 = float4(0.0f), cs1 = float4(0.0f), cs2 = float4(0.0f);
    uint c_base = 0u;
    if (sg <= 3u) {
        device const ushort *wp;
        if (sg == 0u) {
            c_base = h * 128u + lane * 4u;
            wp = qw + c_base * 4u;
        } else {
            uint kch = (h * 3u + (sg - 1u)) * 128u + lane * 4u;
            c_base = 3072u + kch;
            wp = kw + kch * 4u;
        }
        w0 = float4(bf16_to_f32(wp[0]), bf16_to_f32(wp[4]), bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
        w1 = float4(bf16_to_f32(wp[1]), bf16_to_f32(wp[5]), bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
        w2 = float4(bf16_to_f32(wp[2]), bf16_to_f32(wp[6]), bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
        w3 = float4(bf16_to_f32(wp[3]), bf16_to_f32(wp[7]), bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
        if (n_rep < 3u) {
            device const float *st = conv_state + c_base * 3u;
            cs0 = float4(st[0], st[3], st[6], st[9]);
            cs1 = float4(st[1], st[4], st[7], st[10]);
            cs2 = float4(st[2], st[5], st[8], st[11]);
        }
        if (n_rep > 0u) {
            uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
            for (uint p = p0; p < n_rep; ++p) {
                float4 rx = *(device const float4 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
                cs0 = cs1; cs1 = cs2; cs2 = rx;
            }
            if (save_rep != 0u) {
                device float *st = conv_state + c_base * 3u;
                st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
                st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
                st[6] = cs0.z; st[7] = cs1.z; st[8] = cs2.z;
                st[9] = cs0.w; st[10] = cs1.w; st[11] = cs2.w;
            }
        }
    } else if (sg <= 6u) {
        uint vch = (h * 3u + (sg - 4u)) * 64u + lane * 2u;
        c_base = 12288u + vch;
        device const ushort *wp = vw + vch * 4u;
        w0.xy = float2(bf16_to_f32(wp[0]), bf16_to_f32(wp[4]));
        w1.xy = float2(bf16_to_f32(wp[1]), bf16_to_f32(wp[5]));
        w2.xy = float2(bf16_to_f32(wp[2]), bf16_to_f32(wp[6]));
        w3.xy = float2(bf16_to_f32(wp[3]), bf16_to_f32(wp[7]));
        if (n_rep < 3u) {
            device const float *st = conv_state + c_base * 3u;
            cs0.xy = float2(st[0], st[3]);
            cs1.xy = float2(st[1], st[4]);
            cs2.xy = float2(st[2], st[5]);
        }
        if (n_rep > 0u) {
            uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
            for (uint p = p0; p < n_rep; ++p) {
                float2 rx = *(device const float2 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
                cs0.xy = cs1.xy; cs1.xy = cs2.xy; cs2.xy = rx;
            }
            if (save_rep != 0u) {
                device float *st = conv_state + c_base * 3u;
                st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
                st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
            }
        }
    }

    for (uint tb = 0; tb < T; tb += 4u) {
        uint tn = min(4u, T - tb);
        if (sg == 0u) {
            for (uint j = 0; j < tn; ++j) {
                uint t = tb + j;
                float4 x = *(device const float4 *)(qkv_gate + ulong(t) * 18432u + c_base);
                float4 y = w0 * cs0 + w1 * cs1 + w2 * cs2 + w3 * x;
                y = y / (1.0f + exp(-y));
                cs0 = cs1; cs1 = cs2; cs2 = x;
                float n2 = simd_sum(dot(y, y));
                ((threadgroup float4 *)sm_q[j])[lane] = y * (rsqrt(n2 + 1e-6f) * 0.08838834764831845f);
                if (save_rep != 0u) {
                    device float *rpw = rep_wr + ulong(t) * REP_STRIDE;
                    *(device float4 *)(rpw + 13920u + c_base) = x;
                    if (lane == 0u) {
                        device const float *gbt = gb + ulong(t) * 96u;
                        rpw[h] = gbt[h];
                        rpw[24u + h * 3u + 0u] = gbt[24u + h * 3u + 0u];
                        rpw[24u + h * 3u + 1u] = gbt[24u + h * 3u + 1u];
                        rpw[24u + h * 3u + 2u] = gbt[24u + h * 3u + 2u];
                    }
                }
            }
        } else if (sg <= 3u) {
            uint r = sg - 1u;
            for (uint j = 0; j < tn; ++j) {
                uint t = tb + j;
                float4 x = *(device const float4 *)(qkv_gate + ulong(t) * 18432u + c_base);
                float4 y = w0 * cs0 + w1 * cs1 + w2 * cs2 + w3 * x;
                y = y / (1.0f + exp(-y));
                cs0 = cs1; cs1 = cs2; cs2 = x;
                float n2 = simd_sum(dot(y, y));
                y *= rsqrt(n2 + 1e-6f);
                ((threadgroup float4 *)sm_k[j][r])[lane] = y;
                if (save_rep != 0u) {
                    device float *rpw = rep_wr + ulong(t) * REP_STRIDE;
                    *(device float4 *)(rpw + 96u + (h * 3u + r) * 128u + lane * 4u) = y;
                    *(device float4 *)(rpw + 13920u + c_base) = x;
                }
            }
        } else if (sg <= 6u) {
            uint r = sg - 4u;
            for (uint j = 0; j < tn; ++j) {
                uint t = tb + j;
                float2 x = *(device const float2 *)(qkv_gate + ulong(t) * 18432u + c_base);
                float2 y = w0.xy * cs0.xy + w1.xy * cs1.xy + w2.xy * cs2.xy + w3.xy * x;
                y = y / (1.0f + exp(-y));
                cs0.xy = cs1.xy; cs1.xy = cs2.xy; cs2.xy = x;
                *(threadgroup float2 *)(sm_v[j][r] + lane * 2u) = y;
                if (save_rep != 0u) {
                    device float *rpw = rep_wr + ulong(t) * REP_STRIDE;
                    *(device float2 *)(rpw + 9312u + (h * 3u + r) * 64u + lane * 2u) = y;
                    *(device float2 *)(rpw + 13920u + c_base) = x;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < tn; ++j) {
            uint t = tb + j;
            device const float *gbt = gb + ulong(t) * 96u;
            float g_exp = gbt[h];
            s0 *= g_exp;
            s1 *= g_exp;
            #pragma unroll
            for (uint r = 0; r < 3u; ++r) {
                float4 kv = ((threadgroup const float4 *)sm_k[j][r])[lane];
                float beta = gbt[24u + h * 3u + r];
                float2 vv = *(threadgroup const float2 *)(sm_v[j][r] + v_base);
                s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
                s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
            }
            float4 qv = ((threadgroup const float4 *)sm_q[j])[lane];
            float o0 = simd_sum(dot(s0, qv));
            float o1 = simd_sum(dot(s1, qv));
            if (lane == 0u) {
                sm_o[t][v_base + 0u] = o0;
                sm_o[t][v_base + 1u] = o1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (save_rep == 0u) {
        *(device float4 *)(S_buf + s_off0) = s0;
        *(device float4 *)(S_buf + s_off1) = s1;
        if (sg <= 3u) {
            device float *st = conv_state + c_base * 3u;
            st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
            st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
            st[6] = cs0.z; st[7] = cs1.z; st[8] = cs2.z;
            st[9] = cs0.w; st[10] = cs1.w; st[11] = cs2.w;
        } else if (sg <= 6u) {
            device float *st = conv_state + c_base * 3u;
            st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
            st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
        }
    }

    if (sg < T) {
        uint t = sg;
        uint i0 = lane * 2u, i1 = i0 + 1u;
        device const float *gp = qkv_gate + ulong(t) * 18432u + 16896u + h * 64u;
        device const ushort *wp = o_norm_w + h * 64u;
        device float *dst = O_out + ulong(t) * 1536u + h * 64u;
        float x0 = sm_o[t][i0] * nc_silu(gp[i0]);
        float x1 = sm_o[t][i1] * nc_silu(gp[i1]);
        float inv = rsqrt(simd_sum(x0 * x0 + x1 * x1) * 0.015625f + 1e-5f);
        dst[i0] = x0 * inv * bf16_to_f32(wp[i0]);
        dst[i1] = x1 * inv * bf16_to_f32(wp[i1]);
    }
}

kernel void nc_gdp_conv_rec_96(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_gate [[buffer(1)]],
    device const float *gb [[buffer(2)]],
    device const float *conv_state [[buffer(3)]],
    device const ushort *qw [[buffer(4)]],
    device const ushort *kw [[buffer(5)]],
    device const ushort *vw [[buffer(6)]],
    device float *S_buf [[buffer(7)]],
    device float *O_buf [[buffer(8)]],
    device const float *rep_rd [[buffer(9)]],
    device float *rep_wr [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], n_rep = cfg[1], save_rep = cfg[2];
    uint vt = tgpig.x, h = tgpig.y;
    uint v_base = vt * 16u;
    const uint REP_STRIDE = 30816u;
    threadgroup float sm_q[4][128];
    threadgroup float sm_k[4][3][128];
    threadgroup float sm_v[4][3][16];

    uint v_row0 = v_base + sg * 2u;
    ulong s_off0 = (ulong(h) * 64u + v_row0) * 128u + lane * 4u;
    ulong s_off1 = s_off0 + 128u;
    float4 s0 = *(device const float4 *)(S_buf + s_off0);
    float4 s1 = *(device const float4 *)(S_buf + s_off1);

    if (n_rep > 0u) {
        for (uint p = 0; p < n_rep; ++p) {
            device const float *rp = rep_rd + ulong(cfg[4u + p]) * REP_STRIDE;
            float g_exp = rp[h];
            s0 *= g_exp;
            s1 *= g_exp;
            #pragma unroll
            for (uint r = 0; r < 3u; ++r) {
                float4 kv = *(device const float4 *)(rp + 96u + (h * 3u + r) * 128u + lane * 4u);
                float beta = rp[24u + h * 3u + r];
                float2 vv = *(device const float2 *)(rp + 9312u + (h * 3u + r) * 64u + v_row0);
                s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
                s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
            }
        }
        if (save_rep != 0u) {
            *(device float4 *)(S_buf + s_off0) = s0;
            *(device float4 *)(S_buf + s_off1) = s1;
        }
    }

    float4 w0 = float4(0.0f), w1 = float4(0.0f), w2 = float4(0.0f), w3 = float4(0.0f);
    float4 cs0 = float4(0.0f), cs1 = float4(0.0f), cs2 = float4(0.0f);
    uint c_base = 0u;
    if (sg <= 3u) {
        device const ushort *wp;
        if (sg == 0u) {
            c_base = h * 128u + lane * 4u;
            wp = qw + c_base * 4u;
        } else {
            uint kch = (h * 3u + (sg - 1u)) * 128u + lane * 4u;
            c_base = 3072u + kch;
            wp = kw + kch * 4u;
        }
        w0 = float4(bf16_to_f32(wp[0]), bf16_to_f32(wp[4]), bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
        w1 = float4(bf16_to_f32(wp[1]), bf16_to_f32(wp[5]), bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
        w2 = float4(bf16_to_f32(wp[2]), bf16_to_f32(wp[6]), bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
        w3 = float4(bf16_to_f32(wp[3]), bf16_to_f32(wp[7]), bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
        if (n_rep < 3u) {
            device const float *st = conv_state + c_base * 3u;
            cs0 = float4(st[0], st[3], st[6], st[9]);
            cs1 = float4(st[1], st[4], st[7], st[10]);
            cs2 = float4(st[2], st[5], st[8], st[11]);
        }
        if (n_rep > 0u) {
            uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
            for (uint p = p0; p < n_rep; ++p) {
                float4 rx = *(device const float4 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
                cs0 = cs1; cs1 = cs2; cs2 = rx;
            }
        }
    } else if (sg <= 6u && lane < 16u) {
        uint vch = (h * 3u + (sg - 4u)) * 64u + v_base + lane;
        c_base = 12288u + vch;
        device const ushort *wp = vw + vch * 4u;
        w0.x = bf16_to_f32(wp[0]); w1.x = bf16_to_f32(wp[1]);
        w2.x = bf16_to_f32(wp[2]); w3.x = bf16_to_f32(wp[3]);
        if (n_rep < 3u) {
            device const float *st = conv_state + c_base * 3u;
            cs0.x = st[0]; cs1.x = st[1]; cs2.x = st[2];
        }
        if (n_rep > 0u) {
            uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
            for (uint p = p0; p < n_rep; ++p) {
                float rx = rep_rd[ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base];
                cs0.x = cs1.x; cs1.x = cs2.x; cs2.x = rx;
            }
        }
    }

    for (uint tb = 0; tb < T; tb += 4u) {
        uint tn = min(4u, T - tb);
        if (sg == 0u) {
            for (uint j = 0; j < tn; ++j) {
                uint t = tb + j;
                float4 x = *(device const float4 *)(qkv_gate + ulong(t) * 18432u + c_base);
                float4 y = w0 * cs0 + w1 * cs1 + w2 * cs2 + w3 * x;
                y = y / (1.0f + exp(-y));
                cs0 = cs1; cs1 = cs2; cs2 = x;
                float n2 = simd_sum(dot(y, y));
                ((threadgroup float4 *)sm_q[j])[lane] = y * (rsqrt(n2 + 1e-6f) * 0.08838834764831845f);
                if (save_rep != 0u && vt == 0u) {
                    device float *rpw = rep_wr + ulong(t) * REP_STRIDE;
                    *(device float4 *)(rpw + 13920u + c_base) = x;
                    if (lane == 0u) {
                        device const float *gbt = gb + ulong(t) * 96u;
                        rpw[h] = gbt[h];
                        rpw[24u + h * 3u + 0u] = gbt[24u + h * 3u + 0u];
                        rpw[24u + h * 3u + 1u] = gbt[24u + h * 3u + 1u];
                        rpw[24u + h * 3u + 2u] = gbt[24u + h * 3u + 2u];
                    }
                }
            }
        } else if (sg <= 3u) {
            uint r = sg - 1u;
            for (uint j = 0; j < tn; ++j) {
                uint t = tb + j;
                float4 x = *(device const float4 *)(qkv_gate + ulong(t) * 18432u + c_base);
                float4 y = w0 * cs0 + w1 * cs1 + w2 * cs2 + w3 * x;
                y = y / (1.0f + exp(-y));
                cs0 = cs1; cs1 = cs2; cs2 = x;
                float n2 = simd_sum(dot(y, y));
                y *= rsqrt(n2 + 1e-6f);
                ((threadgroup float4 *)sm_k[j][r])[lane] = y;
                if (save_rep != 0u && vt == 0u) {
                    device float *rpw = rep_wr + ulong(t) * REP_STRIDE;
                    *(device float4 *)(rpw + 96u + (h * 3u + r) * 128u + lane * 4u) = y;
                    *(device float4 *)(rpw + 13920u + c_base) = x;
                }
            }
        } else if (sg <= 6u && lane < 16u) {
            uint r = sg - 4u;
            for (uint j = 0; j < tn; ++j) {
                uint t = tb + j;
                float x = qkv_gate[ulong(t) * 18432u + c_base];
                float y = nc_silu(w0.x * cs0.x + w1.x * cs1.x + w2.x * cs2.x + w3.x * x);
                cs0.x = cs1.x; cs1.x = cs2.x; cs2.x = x;
                sm_v[j][r][lane] = y;
                if (save_rep != 0u) {
                    device float *rpw = rep_wr + ulong(t) * REP_STRIDE;
                    rpw[9312u + (h * 3u + r) * 64u + v_base + lane] = y;
                    rpw[13920u + c_base] = x;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < tn; ++j) {
            uint t = tb + j;
            device const float *gbt = gb + ulong(t) * 96u;
            float g_exp = gbt[h];
            s0 *= g_exp;
            s1 *= g_exp;
            #pragma unroll
            for (uint r = 0; r < 3u; ++r) {
                float4 kv = ((threadgroup const float4 *)sm_k[j][r])[lane];
                float beta = gbt[24u + h * 3u + r];
                float2 vv = *(threadgroup const float2 *)(sm_v[j][r] + sg * 2u);
                s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
                s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
            }
            float4 qv = ((threadgroup const float4 *)sm_q[j])[lane];
            float o0 = simd_sum(dot(s0, qv));
            float o1 = simd_sum(dot(s1, qv));
            if (lane == 0u) {
                *(device float2 *)(O_buf + ulong(t) * 1536u + h * 64u + v_row0) = float2(o0, o1);
            }
        }
        if (tb + 4u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (save_rep == 0u) {
        *(device float4 *)(S_buf + s_off0) = s0;
        *(device float4 *)(S_buf + s_off1) = s1;
    }
}

kernel void nc_gdp_o_norm_conv(
    constant uint *cfg [[buffer(0)]],
    device const float *O_in [[buffer(1)]],
    device const float *qkv_gate [[buffer(2)]],
    device const ushort *o_norm_w [[buffer(3)]],
    device float *O_out [[buffer(4)]],
    device float *conv_state [[buffer(5)]],
    device const float *rep_rd [[buffer(6)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], n_rep = cfg[1], save_rep = cfg[2];
    uint h = tgpig;
    const uint REP_STRIDE = 30816u;

    uint base = h * 64u;
    uint i0 = lane * 2u, i1 = i0 + 1u;
    float w_a = bf16_to_f32(o_norm_w[base + i0]);
    float w_b = bf16_to_f32(o_norm_w[base + i1]);
    for (uint t = sg; t < T; t += 8u) {
        device const float *op = O_in + ulong(t) * 1536u + base;
        device const float *gp = qkv_gate + ulong(t) * 18432u + 16896u + base;
        device float *dst = O_out + ulong(t) * 1536u + base;
        float x0 = op[i0] * nc_silu(gp[i0]);
        float x1 = op[i1] * nc_silu(gp[i1]);
        float inv = rsqrt(simd_sum(x0 * x0 + x1 * x1) * 0.015625f + 1e-5f);
        dst[i0] = x0 * inv * w_a;
        dst[i1] = x1 * inv * w_b;
    }

    if (n_rep > 0u || save_rep == 0u) {
        bool need_old = !((n_rep >= 3u) || (save_rep == 0u && T >= 3u));
        if (sg <= 3u) {
            uint c_base = (sg == 0u) ? (h * 128u + lane * 4u)
                                     : (3072u + (h * 3u + (sg - 1u)) * 128u + lane * 4u);
            device float *st = conv_state + c_base * 3u;
            float4 cs0 = float4(0.0f), cs1 = float4(0.0f), cs2 = float4(0.0f);
            if (need_old) {
                cs0 = float4(st[0], st[3], st[6], st[9]);
                cs1 = float4(st[1], st[4], st[7], st[10]);
                cs2 = float4(st[2], st[5], st[8], st[11]);
            }
            if (n_rep > 0u) {
                uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
                for (uint p = p0; p < n_rep; ++p) {
                    float4 rx = *(device const float4 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
                    cs0 = cs1; cs1 = cs2; cs2 = rx;
                }
            }
            if (save_rep == 0u) {
                uint t0 = (T > 3u) ? (T - 3u) : 0u;
                for (uint t = t0; t < T; ++t) {
                    float4 rx = *(device const float4 *)(qkv_gate + ulong(t) * 18432u + c_base);
                    cs0 = cs1; cs1 = cs2; cs2 = rx;
                }
            }
            st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
            st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
            st[6] = cs0.z; st[7] = cs1.z; st[8] = cs2.z;
            st[9] = cs0.w; st[10] = cs1.w; st[11] = cs2.w;
        } else if (sg <= 6u) {
            uint c_base = 12288u + (h * 3u + (sg - 4u)) * 64u + lane * 2u;
            device float *st = conv_state + c_base * 3u;
            float2 cs0 = float2(0.0f), cs1 = float2(0.0f), cs2 = float2(0.0f);
            if (need_old) {
                cs0 = float2(st[0], st[3]);
                cs1 = float2(st[1], st[4]);
                cs2 = float2(st[2], st[5]);
            }
            if (n_rep > 0u) {
                uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
                for (uint p = p0; p < n_rep; ++p) {
                    float2 rx = *(device const float2 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
                    cs0 = cs1; cs1 = cs2; cs2 = rx;
                }
            }
            if (save_rep == 0u) {
                uint t0 = (T > 3u) ? (T - 3u) : 0u;
                for (uint t = t0; t < T; ++t) {
                    float2 rx = *(device const float2 *)(qkv_gate + ulong(t) * 18432u + c_base);
                    cs0 = cs1; cs1 = cs2; cs2 = rx;
                }
            }
            st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
            st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
        }
    }
}

static inline float4 nc_tree_pick4(int a, float4 cs0, float4 cs1, float4 cs2, thread const float4 cx[8]) {
    if (a == -3) return cs0;
    if (a == -2) return cs1;
    if (a == -1) return cs2;
    return cx[a];
}

static inline float nc_tree_pick1(int a, float cs0, float cs1, float cs2, thread const float cx[8]) {
    if (a == -3) return cs0;
    if (a == -2) return cs1;
    if (a == -1) return cs2;
    return cx[a];
}

kernel void nc_gdp_conv_rec_tree_192(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_gate [[buffer(1)]],
    device const float *gb [[buffer(2)]],
    device const float *conv_state [[buffer(3)]],
    device const ushort *qw [[buffer(4)]],
    device const ushort *kw [[buffer(5)]],
    device const ushort *vw [[buffer(6)]],
    device float *S_buf [[buffer(7)]],
    device float *O_buf [[buffer(8)]],
    device const float *rep_rd [[buffer(9)]],
    device float *rep_wr [[buffer(10)]],
    constant int *tcfg [[buffer(11)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], n_rep = cfg[1], save_rep = cfg[2];
    uint vt = tgpig.x, h = tgpig.y;
    uint v_base = vt * 8u;
    const uint REP_STRIDE = 30816u;
    threadgroup float sm_q[128];
    threadgroup float sm_k[3][128];
    threadgroup float sm_v[3][8];
    threadgroup float sm_S[6][8][128];

    uint v_row0 = v_base + sg * 2u;
    ulong s_off0 = (ulong(h) * 64u + v_row0) * 128u + lane * 4u;
    ulong s_off1 = s_off0 + 128u;
    float4 s0 = *(device const float4 *)(S_buf + s_off0);
    float4 s1 = *(device const float4 *)(S_buf + s_off1);

    if (n_rep > 0u) {
        for (uint p = 0; p < n_rep; ++p) {
            device const float *rp = rep_rd + ulong(cfg[4u + p]) * REP_STRIDE;
            float g_exp = rp[h];
            s0 *= g_exp;
            s1 *= g_exp;
            #pragma unroll
            for (uint r = 0; r < 3u; ++r) {
                float4 kv = *(device const float4 *)(rp + 96u + (h * 3u + r) * 128u + lane * 4u);
                float beta = rp[24u + h * 3u + r];
                float2 vv = *(device const float2 *)(rp + 9312u + (h * 3u + r) * 64u + v_row0);
                s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
                s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
            }
        }
        if (save_rep != 0u) {
            *(device float4 *)(S_buf + s_off0) = s0;
            *(device float4 *)(S_buf + s_off1) = s1;
        }
    }

    uint c_base;
    device const ushort *wp;
    if (sg == 0u) {
        c_base = h * 128u + lane * 4u;
        wp = qw + c_base * 4u;
    } else {
        uint kch = (h * 3u + (sg - 1u)) * 128u + lane * 4u;
        c_base = 3072u + kch;
        wp = kw + kch * 4u;
    }
    float4 w0 = float4(bf16_to_f32(wp[0]), bf16_to_f32(wp[4]), bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
    float4 w1 = float4(bf16_to_f32(wp[1]), bf16_to_f32(wp[5]), bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
    float4 w2 = float4(bf16_to_f32(wp[2]), bf16_to_f32(wp[6]), bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
    float4 w3 = float4(bf16_to_f32(wp[3]), bf16_to_f32(wp[7]), bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
    float4 cs0 = float4(0.0f), cs1 = float4(0.0f), cs2 = float4(0.0f);
    if (n_rep < 3u) {
        device const float *st = conv_state + c_base * 3u;
        cs0 = float4(st[0], st[3], st[6], st[9]);
        cs1 = float4(st[1], st[4], st[7], st[10]);
        cs2 = float4(st[2], st[5], st[8], st[11]);
    }
    if (n_rep > 0u) {
        uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
        for (uint p = p0; p < n_rep; ++p) {
            float4 rx = *(device const float4 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
            cs0 = cs1; cs1 = cs2; cs2 = rx;
        }
    }

    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    uint vc = 0u;
    bool has_v = (sg < 3u && lane < 8u);
    if (has_v) {
        uint vch = (h * 3u + sg) * 64u + v_base + lane;
        vc = 12288u + vch;
        device const ushort *vwp = vw + vch * 4u;
        vw0 = bf16_to_f32(vwp[0]); vw1 = bf16_to_f32(vwp[1]);
        vw2 = bf16_to_f32(vwp[2]); vw3 = bf16_to_f32(vwp[3]);
        if (n_rep < 3u) {
            device const float *vst = conv_state + vc * 3u;
            vs0 = vst[0]; vs1 = vst[1]; vs2 = vst[2];
        }
        if (n_rep > 0u) {
            uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
            for (uint p = p0; p < n_rep; ++p) {
                float rx = rep_rd[ulong(cfg[4u + p]) * REP_STRIDE + 13920u + vc];
                vs0 = vs1; vs1 = vs2; vs2 = rx;
            }
        }
    }

    float4 cx[8];
    float vx_arr[8];
    uint save_lo = as_type<uint>(tcfg[24]), save_hi = as_type<uint>(tcfg[25]);
    uint load_lo = as_type<uint>(tcfg[26]), load_hi = as_type<uint>(tcfg[27]);

    for (uint t = 0; t < T; ++t) {
        device const float *qkv_t = qkv_gate + ulong(t) * 18432u;
        device float *rpw = rep_wr + ulong(t) * REP_STRIDE;
        int a0 = tcfg[t * 3u + 0u];
        int a1 = tcfg[t * 3u + 1u];
        int a2 = tcfg[t * 3u + 2u];
        float4 x = *(device const float4 *)(qkv_t + c_base);
        cx[t] = x;
        float4 c0 = nc_tree_pick4(a0, cs0, cs1, cs2, cx);
        float4 c1 = nc_tree_pick4(a1, cs0, cs1, cs2, cx);
        float4 c2 = nc_tree_pick4(a2, cs0, cs1, cs2, cx);
        float4 y = w0 * c0 + w1 * c1 + w2 * c2 + w3 * x;
        y = y / (1.0f + exp(-y));
        float n2 = simd_sum(dot(y, y));
        if (sg == 0u) {
            ((threadgroup float4 *)sm_q)[lane] = y * (rsqrt(n2 + 1e-6f) * 0.08838834764831845f);
            if (save_rep != 0u && vt == 0u) {
                *(device float4 *)(rpw + 13920u + c_base) = x;
                if (lane == 0u) {
                    device const float *gbt = gb + ulong(t) * 96u;
                    rpw[h] = gbt[h];
                    rpw[24u + h * 3u + 0u] = gbt[24u + h * 3u + 0u];
                    rpw[24u + h * 3u + 1u] = gbt[24u + h * 3u + 1u];
                    rpw[24u + h * 3u + 2u] = gbt[24u + h * 3u + 2u];
                }
            }
        } else {
            uint r = sg - 1u;
            y *= rsqrt(n2 + 1e-6f);
            ((threadgroup float4 *)sm_k[r])[lane] = y;
            if (save_rep != 0u && vt == 0u) {
                *(device float4 *)(rpw + 96u + (h * 3u + r) * 128u + lane * 4u) = y;
                *(device float4 *)(rpw + 13920u + c_base) = x;
            }
        }
        if (has_v) {
            float vx = qkv_t[vc];
            vx_arr[t] = vx;
            float v0 = nc_tree_pick1(a0, vs0, vs1, vs2, vx_arr);
            float v1 = nc_tree_pick1(a1, vs0, vs1, vs2, vx_arr);
            float v2 = nc_tree_pick1(a2, vs0, vs1, vs2, vx_arr);
            float vy = nc_silu(vw0 * v0 + vw1 * v1 + vw2 * v2 + vw3 * vx);
            sm_v[sg][lane] = vy;
            if (save_rep != 0u) {
                rpw[9312u + (h * 3u + sg) * 64u + v_base + lane] = vy;
                rpw[13920u + vc] = vx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lslot = ((t < 4u ? load_lo : load_hi) >> ((t & 3u) * 8u)) & 0xFFu;
        if (lslot < 6u) {
            s0 = *(threadgroup const float4 *)(sm_S[lslot][sg * 2u + 0u] + lane * 4u);
            s1 = *(threadgroup const float4 *)(sm_S[lslot][sg * 2u + 1u] + lane * 4u);
        }

        device const float *gbt = gb + ulong(t) * 96u;
        float g_exp = gbt[h];
        s0 *= g_exp;
        s1 *= g_exp;
        #pragma unroll
        for (uint r = 0; r < 3u; ++r) {
            float4 kv = ((threadgroup const float4 *)sm_k[r])[lane];
            float beta = gbt[24u + h * 3u + r];
            float2 vv = *(threadgroup const float2 *)(sm_v[r] + sg * 2u);
            s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
            s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
        }
        float4 qv = ((threadgroup const float4 *)sm_q)[lane];
        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        if (lane == 0u) {
            *(device float2 *)(O_buf + ulong(t) * 1536u + h * 64u + v_row0) = float2(o0, o1);
        }
        uint sslot = ((t < 4u ? save_lo : save_hi) >> ((t & 3u) * 8u)) & 0xFFu;
        if (sslot < 6u) {
            *(threadgroup float4 *)(sm_S[sslot][sg * 2u + 0u] + lane * 4u) = s0;
            *(threadgroup float4 *)(sm_S[sslot][sg * 2u + 1u] + lane * 4u) = s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (save_rep == 0u) {
        *(device float4 *)(S_buf + s_off0) = s0;
        *(device float4 *)(S_buf + s_off1) = s1;
    }
}

kernel void nc_gdp_commit_S(
    constant uint *cfg [[buffer(0)]],
    device float *S_buf [[buffer(1)]],
    device const float *rep_rd [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint n_rep = cfg[1];
    if (n_rep == 0u) return;
    uint vt = tgpig.x, h = tgpig.y;
    uint v_base = vt * 16u;
    const uint REP_STRIDE = 30816u;

    uint v_row0 = v_base + sg * 2u;
    ulong s_off0 = (ulong(h) * 64u + v_row0) * 128u + lane * 4u;
    ulong s_off1 = s_off0 + 128u;
    float4 s0 = *(device const float4 *)(S_buf + s_off0);
    float4 s1 = *(device const float4 *)(S_buf + s_off1);

    for (uint p = 0; p < n_rep; ++p) {
        device const float *rp = rep_rd + ulong(cfg[4u + p]) * REP_STRIDE;
        float g_exp = rp[h];
        s0 *= g_exp;
        s1 *= g_exp;
        #pragma unroll
        for (uint r = 0; r < 3u; ++r) {
            float4 kv = *(device const float4 *)(rp + 96u + (h * 3u + r) * 128u + lane * 4u);
            float beta = rp[24u + h * 3u + r];
            float2 vv = *(device const float2 *)(rp + 9312u + (h * 3u + r) * 64u + v_row0);
            s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
            s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
        }
    }
    *(device float4 *)(S_buf + s_off0) = s0;
    *(device float4 *)(S_buf + s_off1) = s1;
}

kernel void nc_gdp_commit_conv(
    constant uint *cfg [[buffer(0)]],
    device float *conv_state [[buffer(1)]],
    device const float *rep_rd [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint n_rep = cfg[1];
    if (n_rep == 0u) return;
    uint h = tgpig;
    const uint REP_STRIDE = 30816u;
    uint p0 = (n_rep > 3u) ? (n_rep - 3u) : 0u;
    if (sg <= 3u) {
        uint c_base = (sg == 0u) ? (h * 128u + lane * 4u)
                                 : (3072u + (h * 3u + (sg - 1u)) * 128u + lane * 4u);
        device float *st = conv_state + c_base * 3u;
        float4 cs0 = float4(0.0f), cs1 = float4(0.0f), cs2 = float4(0.0f);
        if (n_rep < 3u) {
            cs0 = float4(st[0], st[3], st[6], st[9]);
            cs1 = float4(st[1], st[4], st[7], st[10]);
            cs2 = float4(st[2], st[5], st[8], st[11]);
        }
        for (uint p = p0; p < n_rep; ++p) {
            float4 rx = *(device const float4 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
            cs0 = cs1; cs1 = cs2; cs2 = rx;
        }
        st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
        st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
        st[6] = cs0.z; st[7] = cs1.z; st[8] = cs2.z;
        st[9] = cs0.w; st[10] = cs1.w; st[11] = cs2.w;
    } else if (sg <= 6u) {
        uint c_base = 12288u + (h * 3u + (sg - 4u)) * 64u + lane * 2u;
        device float *st = conv_state + c_base * 3u;
        float2 cs0 = float2(0.0f), cs1 = float2(0.0f), cs2 = float2(0.0f);
        if (n_rep < 3u) {
            cs0 = float2(st[0], st[3]);
            cs1 = float2(st[1], st[4]);
            cs2 = float2(st[2], st[5]);
        }
        for (uint p = p0; p < n_rep; ++p) {
            float2 rx = *(device const float2 *)(rep_rd + ulong(cfg[4u + p]) * REP_STRIDE + 13920u + c_base);
            cs0 = cs1; cs1 = cs2; cs2 = rx;
        }
        st[0] = cs0.x; st[1] = cs1.x; st[2] = cs2.x;
        st[3] = cs0.y; st[4] = cs1.y; st[5] = cs2.y;
    }
}

kernel void nc_gdp_conv_norm_prefill_2d(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *conv_state [[buffer(2)]],
    device const ushort *qw [[buffer(3)]],
    device const ushort *kw [[buffer(4)]],
    device const ushort *vw [[buffer(5)]],
    device float *qkv_out [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], stride = cfg[1];
    uint gid_sg = tgpig.x * 4u + sg;
    uint t0 = tgpig.y * 16u;
    if (gid_sg >= 132u || t0 >= T) return;
    uint c_base, mode;
    device const ushort *wp;
    if (gid_sg < 24u) {
        c_base = gid_sg * 128u + lane * 4u;
        wp = qw + c_base * 4u;
        mode = 0u;
    } else if (gid_sg < 96u) {
        uint kch = (gid_sg - 24u) * 128u + lane * 4u;
        c_base = 3072u + kch;
        wp = kw + kch * 4u;
        mode = 1u;
    } else {
        uint vch = (gid_sg - 96u) * 128u + lane * 4u;
        c_base = 12288u + vch;
        wp = vw + vch * 4u;
        mode = 2u;
    }
    float4 w0 = float4(bf16_to_f32(wp[0]), bf16_to_f32(wp[4]), bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
    float4 w1 = float4(bf16_to_f32(wp[1]), bf16_to_f32(wp[5]), bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
    float4 w2 = float4(bf16_to_f32(wp[2]), bf16_to_f32(wp[6]), bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
    float4 w3 = float4(bf16_to_f32(wp[3]), bf16_to_f32(wp[7]), bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
    float4 s0, s1, s2;
    if (t0 == 0u) {
        device const float *st = conv_state + c_base * 3u;
        s0 = float4(st[0], st[3], st[6], st[9]);
        s1 = float4(st[1], st[4], st[7], st[10]);
        s2 = float4(st[2], st[5], st[8], st[11]);
    } else {
        s0 = *(device const float4 *)(qkv_in + ulong(t0 - 3u) * stride + c_base);
        s1 = *(device const float4 *)(qkv_in + ulong(t0 - 2u) * stride + c_base);
        s2 = *(device const float4 *)(qkv_in + ulong(t0 - 1u) * stride + c_base);
    }
    uint t1 = min(T, t0 + 16u);
    for (uint t = t0; t < t1; ++t) {
        float4 x = *(device const float4 *)(qkv_in + ulong(t) * stride + c_base);
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        y = y / (1.0f + exp(-y));
        s0 = s1; s1 = s2; s2 = x;
        if (mode == 0u) {
            y *= rsqrt(simd_sum(dot(y, y)) + 1e-6f) * 0.08838834764831845f;
        } else if (mode == 1u) {
            y *= rsqrt(simd_sum(dot(y, y)) + 1e-6f);
        }
        *(device float4 *)(qkv_out + ulong(t) * 16896u + c_base) = y;
    }
}

kernel void nc_gdp_rec_prefill_v2(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_norm [[buffer(1)]],
    device const float *gb [[buffer(2)]],
    device float *S_buf [[buffer(3)]],
    device float *O_buf [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0];
    uint v_base = (tgpig.x * 4u + sg) * 2u;
    uint h = tgpig.y;
    device float4 *Sp0 = (device float4 *)(S_buf + (ulong(h) * 64u + v_base + 0u) * 128u + lane * 4u);
    device float4 *Sp1 = (device float4 *)(S_buf + (ulong(h) * 64u + v_base + 1u) * 128u + lane * 4u);
    float4 s0 = *Sp0;
    float4 s1 = *Sp1;
    for (uint t = 0; t < T; ++t) {
        device const float *qt = qkv_norm + ulong(t) * 16896u;
        device const float *gbt = gb + ulong(t) * 96u;
        float g_exp = gbt[h];
        s0 *= g_exp;
        s1 *= g_exp;
        #pragma unroll
        for (uint r = 0; r < 3u; ++r) {
            float4 kv = *(device const float4 *)(qt + 3072u + (h * 3u + r) * 128u + lane * 4u);
            float2 vv = *(device const float2 *)(qt + 12288u + (h * 3u + r) * 64u + v_base);
            float beta = gbt[24u + h * 3u + r];
            s0 = fma((vv.x - simd_sum(dot(s0, kv))) * beta, kv, s0);
            s1 = fma((vv.y - simd_sum(dot(s1, kv))) * beta, kv, s1);
        }
        float4 qv = *(device const float4 *)(qt + h * 128u + lane * 4u);
        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        if (lane == 0u) {
            *(device float2 *)(O_buf + ulong(t) * 1536u + h * 64u + v_base) = float2(o0, o1);
        }
    }
    *Sp0 = s0;
    *Sp1 = s1;
}

kernel void nc_gdp_o_norm_pf(
    constant uint *cfg [[buffer(0)]],
    device const float *O_in [[buffer(1)]],
    device const float *qkv_gate [[buffer(2)]],
    device const ushort *o_norm_w [[buffer(3)]],
    device float *O_out [[buffer(4)]],
    device float *conv_state [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint stride = cfg[0], T = cfg[1];
    uint h = tgpig.x;
    uint t = tgpig.y;
    uint base = h * 64u;
    device const float *op = O_in + ulong(t) * 1536u + base;
    device const float *gp = qkv_gate + ulong(t) * stride + 16896u + base;
    device const ushort *wp = o_norm_w + base;
    device float *dst = O_out + ulong(t) * 1536u + base;

    uint i0 = lane * 2u;
    uint i1 = i0 + 1u;
    float x0 = op[i0] * nc_silu(gp[i0]);
    float x1 = op[i1] * nc_silu(gp[i1]);
    float ss = simd_sum(x0 * x0 + x1 * x1);
    float inv = rsqrt(ss * 0.015625f + 1e-5f);
    dst[i0] = x0 * inv * bf16_to_f32(wp[i0]);
    dst[i1] = x1 * inv * bf16_to_f32(wp[i1]);

    if (t + 1u == T && T >= 3u) {
        device const float *q0 = qkv_gate + ulong(T - 3u) * stride;
        device const float *q1 = qkv_gate + ulong(T - 2u) * stride;
        device const float *q2 = qkv_gate + ulong(T - 1u) * stride;
        {
            uint c_base = h * 128u + lane * 4u;
            float4 s0 = *(device const float4 *)(q0 + c_base);
            float4 s1 = *(device const float4 *)(q1 + c_base);
            float4 s2 = *(device const float4 *)(q2 + c_base);
            device float *st = conv_state + c_base * 3u;
            st[0] = s0.x; st[1] = s1.x; st[2] = s2.x;
            st[3] = s0.y; st[4] = s1.y; st[5] = s2.y;
            st[6] = s0.z; st[7] = s1.z; st[8] = s2.z;
            st[9] = s0.w; st[10] = s1.w; st[11] = s2.w;
        }
        #pragma unroll
        for (uint r = 0; r < 3u; ++r) {
            uint c_base = 3072u + (h * 3u + r) * 128u + lane * 4u;
            float4 s0 = *(device const float4 *)(q0 + c_base);
            float4 s1 = *(device const float4 *)(q1 + c_base);
            float4 s2 = *(device const float4 *)(q2 + c_base);
            device float *st = conv_state + c_base * 3u;
            st[0] = s0.x; st[1] = s1.x; st[2] = s2.x;
            st[3] = s0.y; st[4] = s1.y; st[5] = s2.y;
            st[6] = s0.z; st[7] = s1.z; st[8] = s2.z;
            st[9] = s0.w; st[10] = s1.w; st[11] = s2.w;
        }
        #pragma unroll
        for (uint r = 0; r < 3u; ++r) {
            uint c_base = 12288u + (h * 3u + r) * 64u + lane * 2u;
            float2 s0 = *(device const float2 *)(q0 + c_base);
            float2 s1 = *(device const float2 *)(q1 + c_base);
            float2 s2 = *(device const float2 *)(q2 + c_base);
            device float *st = conv_state + c_base * 3u;
            st[0] = s0.x; st[1] = s1.x; st[2] = s2.x;
            st[3] = s0.y; st[4] = s1.y; st[5] = s2.y;
        }
    }
}

kernel void nc_mqa_kv_write(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device half *k_cache [[buffer(2)]],
    device half *v_cache [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], pos0 = cfg[1];
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 256 || t >= T) return;
    ulong src = ulong(t) * 4608;
    ulong dst = ulong(pos0 + t) * 256 + d;
    k_cache[dst] = half(qkv[src + 4096 + d]);
    v_cache[dst] = half(qkv[src + 4352 + d]);
}

kernel void nc_mqa_attn(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint pos0 = cfg[0];
    uint h = tgpig.x;
    uint t = tgpig.y;
    uint seq_len = pos0 + t + 1;
    device const float *qp = qkv + ulong(t) * 4608 + h * 256;

    float q0 = qp[lane * 8 + 0], q1 = qp[lane * 8 + 1], q2 = qp[lane * 8 + 2], q3 = qp[lane * 8 + 3];
    float q4 = qp[lane * 8 + 4], q5 = qp[lane * 8 + 5], q6 = qp[lane * 8 + 6], q7 = qp[lane * 8 + 7];
    const float sc = 0.0625f;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint s = sg; s < seq_len; s += 4) {
        device const half *kp = k_cache + ulong(s) * 256 + lane * 8;
        float dot = q0 * float(kp[0]) + q1 * float(kp[1]) + q2 * float(kp[2]) + q3 * float(kp[3])
                  + q4 * float(kp[4]) + q5 * float(kp[5]) + q6 * float(kp[6]) + q7 * float(kp[7]);
        float score = simd_sum(dot) * sc;
        float mn = max(m, score);
        float alpha = exp(m - mn);
        float p = exp(score - mn);
        l = l * alpha + p;
        device const half *vp = v_cache + ulong(s) * 256 + lane * 8;
        o0 = o0 * alpha + p * float(vp[0]);
        o1 = o1 * alpha + p * float(vp[1]);
        o2 = o2 * alpha + p * float(vp[2]);
        o3 = o3 * alpha + p * float(vp[3]);
        o4 = o4 * alpha + p * float(vp[4]);
        o5 = o5 * alpha + p * float(vp[5]);
        o6 = o6 * alpha + p * float(vp[6]);
        o7 = o7 * alpha + p * float(vp[7]);
        m = mn;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 256];
    if (lane == 0) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg * 256 + lane * 8 + 0] = o0; sm_o[sg * 256 + lane * 8 + 1] = o1;
    sm_o[sg * 256 + lane * 8 + 2] = o2; sm_o[sg * 256 + lane * 8 + 3] = o3;
    sm_o[sg * 256 + lane * 8 + 4] = o4; sm_o[sg * 256 + lane * 8 + 5] = o5;
    sm_o[sg * 256 + lane * 8 + 6] = o6; sm_o[sg * 256 + lane * 8 + 7] = o7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128) {
        float mg = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = exp(sm_m[0] - mg), w1 = exp(sm_m[1] - mg);
        float w2 = exp(sm_m[2] - mg), w3 = exp(sm_m[3] - mg);
        float inv_l = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
        device float *dst = out + ulong(t) * 4096 + h * 256;
        for (uint d = tid; d < 256; d += 128) {
            float val = sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1
                      + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3;
            dst[d] = val * inv_l;
        }
    }
}

static inline ushort nc_mqa_fm(ushort l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
static inline ushort nc_mqa_fn(ushort l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }
static inline float2 nc_mqa_te_f2(thread const simdgroup_float8x8 &m) {
    return float2(m.thread_elements()[0], m.thread_elements()[1]);
}
static inline void nc_mqa_set_h2(thread simdgroup_half8x8 &m, half2 v) {
    m.thread_elements()[0] = v.x;
    m.thread_elements()[1] = v.y;
}

kernel void nc_mqa_kv_write_v4(
    constant uint *cfg [[buffer(0)]],
    device const float4 *qkv [[buffer(1)]],
    device half4 *k_cache [[buffer(2)]],
    device half4 *v_cache [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], pos0 = cfg[1];
    uint d4 = gid.x, t = gid.y;
    if (d4 >= 64u || t >= T) return;
    ulong src = ulong(t) * 1152u;
    ulong dst = ulong(pos0 + t) * 64u + d4;
    k_cache[dst] = half4(qkv[src + 1024u + d4]);
    v_cache[dst] = half4(qkv[src + 1088u + d4]);
}

kernel void nc_mqa_kv_only_v4(
    constant uint *cfg [[buffer(0)]],
    device const float4 *kv [[buffer(1)]],
    device half4 *k_cache [[buffer(2)]],
    device half4 *v_cache [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], pos0 = cfg[1];
    uint d4 = gid.x, t = gid.y;
    if (d4 >= 64u || t >= T) return;
    ulong src = ulong(t) * 128u;
    ulong dst = ulong(pos0 + t) * 64u + d4;
    k_cache[dst] = half4(kv[src + d4]);
    v_cache[dst] = half4(kv[src + 64u + d4]);
}

kernel void nc_mqa_kv_compact_v4(
    constant uint *cfg [[buffer(0)]],
    device half4 *k_cache [[buffer(1)]],
    device half4 *v_cache [[buffer(2)]],
    ushort tid [[thread_index_in_threadgroup]])
{
    if (tid >= 64u) return;
    uint pos0 = cfg[0];
    uint n_acc = cfg[1];
    half4 ks[8], vs[8];
    for (uint j = 1u; j < n_acc; ++j) {
        uint src_node = cfg[2u + j];
        ulong src = ulong(pos0 + src_node) * 64u + tid;
        ks[j] = k_cache[src];
        vs[j] = v_cache[src];
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint j = 1u; j < n_acc; ++j) {
        ulong dst = ulong(pos0 + j) * 64u + tid;
        k_cache[dst] = ks[j];
        v_cache[dst] = vs[j];
    }
}

#define NC_BK64_DECL_Q_O \
    simdgroup_half8x8 mq0, mq1, mq2, mq3, mq4, mq5, mq6, mq7; \
    simdgroup_half8x8 mq8, mq9, mq10, mq11, mq12, mq13, mq14, mq15; \
    { \
        device const float *qr = qkv + ulong(tok) * 4608 + ulong(h0 + rm) * 256 + d0 + cn; \
        nc_mqa_set_h2(mq0,  half2(qr[0],   qr[1]));   nc_mqa_set_h2(mq1,  half2(qr[8],   qr[9])); \
        nc_mqa_set_h2(mq2,  half2(qr[16],  qr[17]));  nc_mqa_set_h2(mq3,  half2(qr[24],  qr[25])); \
        nc_mqa_set_h2(mq4,  half2(qr[32],  qr[33]));  nc_mqa_set_h2(mq5,  half2(qr[40],  qr[41])); \
        nc_mqa_set_h2(mq6,  half2(qr[48],  qr[49]));  nc_mqa_set_h2(mq7,  half2(qr[56],  qr[57])); \
        nc_mqa_set_h2(mq8,  half2(qr[64],  qr[65]));  nc_mqa_set_h2(mq9,  half2(qr[72],  qr[73])); \
        nc_mqa_set_h2(mq10, half2(qr[80],  qr[81]));  nc_mqa_set_h2(mq11, half2(qr[88],  qr[89])); \
        nc_mqa_set_h2(mq12, half2(qr[96],  qr[97]));  nc_mqa_set_h2(mq13, half2(qr[104], qr[105])); \
        nc_mqa_set_h2(mq14, half2(qr[112], qr[113])); nc_mqa_set_h2(mq15, half2(qr[120], qr[121])); \
    } \
    simdgroup_float8x8 mo0  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo1  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo2  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo3  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo4  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo5  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo6  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo7  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo8  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo9  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo14 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    simdgroup_float8x8 mo15 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f)

#define NC_BK64_RESCALE_O(A) do { \
    mo0.thread_elements()  *= (A); mo1.thread_elements()  *= (A); \
    mo2.thread_elements()  *= (A); mo3.thread_elements()  *= (A); \
    mo4.thread_elements()  *= (A); mo5.thread_elements()  *= (A); \
    mo6.thread_elements()  *= (A); mo7.thread_elements()  *= (A); \
    mo8.thread_elements()  *= (A); mo9.thread_elements()  *= (A); \
    mo10.thread_elements() *= (A); mo11.thread_elements() *= (A); \
    mo12.thread_elements() *= (A); mo13.thread_elements() *= (A); \
    mo14.thread_elements() *= (A); mo15.thread_elements() *= (A); \
} while (0)

#define NC_BK64_STORE_O(DST, INV) do { \
    *(device float2 *)((DST) + 0)   = nc_mqa_te_f2(mo0)  * (INV); \
    *(device float2 *)((DST) + 8)   = nc_mqa_te_f2(mo1)  * (INV); \
    *(device float2 *)((DST) + 16)  = nc_mqa_te_f2(mo2)  * (INV); \
    *(device float2 *)((DST) + 24)  = nc_mqa_te_f2(mo3)  * (INV); \
    *(device float2 *)((DST) + 32)  = nc_mqa_te_f2(mo4)  * (INV); \
    *(device float2 *)((DST) + 40)  = nc_mqa_te_f2(mo5)  * (INV); \
    *(device float2 *)((DST) + 48)  = nc_mqa_te_f2(mo6)  * (INV); \
    *(device float2 *)((DST) + 56)  = nc_mqa_te_f2(mo7)  * (INV); \
    *(device float2 *)((DST) + 64)  = nc_mqa_te_f2(mo8)  * (INV); \
    *(device float2 *)((DST) + 72)  = nc_mqa_te_f2(mo9)  * (INV); \
    *(device float2 *)((DST) + 80)  = nc_mqa_te_f2(mo10) * (INV); \
    *(device float2 *)((DST) + 88)  = nc_mqa_te_f2(mo11) * (INV); \
    *(device float2 *)((DST) + 96)  = nc_mqa_te_f2(mo12) * (INV); \
    *(device float2 *)((DST) + 104) = nc_mqa_te_f2(mo13) * (INV); \
    *(device float2 *)((DST) + 112) = nc_mqa_te_f2(mo14) * (INV); \
    *(device float2 *)((DST) + 120) = nc_mqa_te_f2(mo15) * (INV); \
} while (0)

#define NC_BK64_QKT_S(PTR, MQ, DOFF) do { \
    simdgroup_half8x8 k0, k1, k2, k3; \
    simdgroup_load(k0, (PTR) + 0  * 256 + d0 + (DOFF), 256, ulong2(0, 0), true); \
    simdgroup_load(k1, (PTR) + 8  * 256 + d0 + (DOFF), 256, ulong2(0, 0), true); \
    simdgroup_load(k2, (PTR) + 16 * 256 + d0 + (DOFF), 256, ulong2(0, 0), true); \
    simdgroup_load(k3, (PTR) + 24 * 256 + d0 + (DOFF), 256, ulong2(0, 0), true); \
    simdgroup_multiply_accumulate(ms0, MQ, k0, ms0); \
    simdgroup_multiply_accumulate(ms1, MQ, k1, ms1); \
    simdgroup_multiply_accumulate(ms2, MQ, k2, ms2); \
    simdgroup_multiply_accumulate(ms3, MQ, k3, ms3); \
} while (0)

#define NC_BK64_QKT_ALL(PTR) \
    NC_BK64_QKT_S(PTR, mq0,  0);   NC_BK64_QKT_S(PTR, mq1,  8);   \
    NC_BK64_QKT_S(PTR, mq2,  16);  NC_BK64_QKT_S(PTR, mq3,  24);  \
    NC_BK64_QKT_S(PTR, mq4,  32);  NC_BK64_QKT_S(PTR, mq5,  40);  \
    NC_BK64_QKT_S(PTR, mq6,  48);  NC_BK64_QKT_S(PTR, mq7,  56);  \
    NC_BK64_QKT_S(PTR, mq8,  64);  NC_BK64_QKT_S(PTR, mq9,  72);  \
    NC_BK64_QKT_S(PTR, mq10, 80);  NC_BK64_QKT_S(PTR, mq11, 88);  \
    NC_BK64_QKT_S(PTR, mq12, 96);  NC_BK64_QKT_S(PTR, mq13, 104); \
    NC_BK64_QKT_S(PTR, mq14, 112); NC_BK64_QKT_S(PTR, mq15, 120)

#define NC_BK64_PV_S(PTR, MP, ROW) do { \
    simdgroup_half8x8 v0, v1, v2, v3, u0, u1, u2, u3; \
    simdgroup_load(v0, (PTR) + (ROW) * 256 + d0 + 0,   256); \
    simdgroup_load(v1, (PTR) + (ROW) * 256 + d0 + 8,   256); \
    simdgroup_load(v2, (PTR) + (ROW) * 256 + d0 + 16,  256); \
    simdgroup_load(v3, (PTR) + (ROW) * 256 + d0 + 24,  256); \
    simdgroup_load(u0, (PTR) + (ROW) * 256 + d0 + 32,  256); \
    simdgroup_load(u1, (PTR) + (ROW) * 256 + d0 + 40,  256); \
    simdgroup_load(u2, (PTR) + (ROW) * 256 + d0 + 48,  256); \
    simdgroup_load(u3, (PTR) + (ROW) * 256 + d0 + 56,  256); \
    simdgroup_multiply_accumulate(mo0,  MP, v0, mo0);  \
    simdgroup_multiply_accumulate(mo1,  MP, v1, mo1);  \
    simdgroup_multiply_accumulate(mo2,  MP, v2, mo2);  \
    simdgroup_multiply_accumulate(mo3,  MP, v3, mo3);  \
    simdgroup_load(v0, (PTR) + (ROW) * 256 + d0 + 64,  256); \
    simdgroup_load(v1, (PTR) + (ROW) * 256 + d0 + 72,  256); \
    simdgroup_load(v2, (PTR) + (ROW) * 256 + d0 + 80,  256); \
    simdgroup_load(v3, (PTR) + (ROW) * 256 + d0 + 88,  256); \
    simdgroup_multiply_accumulate(mo4,  MP, u0, mo4);  \
    simdgroup_multiply_accumulate(mo5,  MP, u1, mo5);  \
    simdgroup_multiply_accumulate(mo6,  MP, u2, mo6);  \
    simdgroup_multiply_accumulate(mo7,  MP, u3, mo7);  \
    simdgroup_load(u0, (PTR) + (ROW) * 256 + d0 + 96,  256); \
    simdgroup_load(u1, (PTR) + (ROW) * 256 + d0 + 104, 256); \
    simdgroup_load(u2, (PTR) + (ROW) * 256 + d0 + 112, 256); \
    simdgroup_load(u3, (PTR) + (ROW) * 256 + d0 + 120, 256); \
    simdgroup_multiply_accumulate(mo8,  MP, v0, mo8);  \
    simdgroup_multiply_accumulate(mo9,  MP, v1, mo9);  \
    simdgroup_multiply_accumulate(mo10, MP, v2, mo10); \
    simdgroup_multiply_accumulate(mo11, MP, v3, mo11); \
    simdgroup_multiply_accumulate(mo12, MP, u0, mo12); \
    simdgroup_multiply_accumulate(mo13, MP, u1, mo13); \
    simdgroup_multiply_accumulate(mo14, MP, u2, mo14); \
    simdgroup_multiply_accumulate(mo15, MP, u3, mo15); \
} while (0)

#define NC_BK64_BODY(T0_START, T0_END64, T0_END32, K_END) \
    for (uint t0 = (T0_START); t0 < (T0_END64); t0 += 64u) { \
        { \
            device const half *kb = k_cache + ulong(t0) * 256; \
            simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
            simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
            simdgroup_float8x8 ms2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
            simdgroup_float8x8 ms3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
            NC_BK64_QKT_ALL(kb); \
            my_s[0]  = nc_mqa_te_f2(ms0); my_s[32] = nc_mqa_te_f2(ms1); \
            my_s[64] = nc_mqa_te_f2(ms2); my_s[96] = nc_mqa_te_f2(ms3); \
        } \
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_float8x8 ms2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_float8x8 ms3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        { \
            device const half *kb2 = k_cache + ulong(t0 + 32u) * 256; \
            NC_BK64_QKT_ALL(kb2); \
            my_s[128] = nc_mqa_te_f2(ms0); my_s[160] = nc_mqa_te_f2(ms1); \
            my_s[192] = nc_mqa_te_f2(ms2); my_s[224] = nc_mqa_te_f2(ms3); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float2 s0 = (my_s[0]  + ot_s[0])   * sc_log2; \
        float2 s1 = (my_s[32] + ot_s[32])  * sc_log2; \
        float2 s2 = (my_s[64] + ot_s[64])  * sc_log2; \
        float2 s3 = (my_s[96] + ot_s[96])  * sc_log2; \
        float2 s4 = (nc_mqa_te_f2(ms0) + ot_s[128]) * sc_log2; \
        float2 s5 = (nc_mqa_te_f2(ms1) + ot_s[160]) * sc_log2; \
        float2 s6 = (nc_mqa_te_f2(ms2) + ot_s[192]) * sc_log2; \
        float2 s7 = (nc_mqa_te_f2(ms3) + ot_s[224]) * sc_log2; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float2 rm2 = max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7))); \
        float rm_b = max(rm2.x, rm2.y); \
        rm_b = max(rm_b, simd_shuffle_xor(rm_b, 1)); \
        rm_b = max(rm_b, simd_shuffle_xor(rm_b, 8)); \
        bool need_up = (l_cur == 0.0f) || (rm_b > m_cur); \
        float m_new = need_up ? rm_b : m_cur; \
        float2 p0 = fast::exp2(s0 - m_new), p1 = fast::exp2(s1 - m_new); \
        float2 p2 = fast::exp2(s2 - m_new), p3 = fast::exp2(s3 - m_new); \
        float2 p4 = fast::exp2(s4 - m_new), p5 = fast::exp2(s5 - m_new); \
        float2 p6 = fast::exp2(s6 - m_new), p7 = fast::exp2(s7 - m_new); \
        float2 ls2 = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)); \
        float ls = ls2.x + ls2.y; \
        ls += simd_shuffle_xor(ls, 1); \
        ls += simd_shuffle_xor(ls, 8); \
        if (simd_any(need_up)) { \
            float alpha = (l_cur > 0.0f) ? fast::exp2(m_cur - m_new) : 0.0f; \
            if (l_cur > 0.0f) NC_BK64_RESCALE_O(alpha); \
            l_cur = l_cur * alpha + ls; \
            m_cur = m_new; \
        } else { \
            l_cur += ls; \
        } \
        simdgroup_half8x8 mp0, mp1, mp2, mp3; \
        nc_mqa_set_h2(mp0, half2(p0)); nc_mqa_set_h2(mp1, half2(p1)); \
        nc_mqa_set_h2(mp2, half2(p2)); nc_mqa_set_h2(mp3, half2(p3)); \
        device const half *vb = v_cache + ulong(t0) * 256; \
        NC_BK64_PV_S(vb, mp0, 0);  NC_BK64_PV_S(vb, mp1, 8);  \
        NC_BK64_PV_S(vb, mp2, 16); NC_BK64_PV_S(vb, mp3, 24); \
        nc_mqa_set_h2(mp0, half2(p4)); nc_mqa_set_h2(mp1, half2(p5)); \
        nc_mqa_set_h2(mp2, half2(p6)); nc_mqa_set_h2(mp3, half2(p7)); \
        NC_BK64_PV_S(vb, mp0, 32); NC_BK64_PV_S(vb, mp1, 40); \
        NC_BK64_PV_S(vb, mp2, 48); NC_BK64_PV_S(vb, mp3, 56); \
    } \
    if ((T0_END32) > (T0_END64)) { \
        device const half *kb = k_cache + ulong(T0_END64) * 256; \
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_float8x8 ms2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        simdgroup_float8x8 ms3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        NC_BK64_QKT_ALL(kb); \
        my_s[0]  = nc_mqa_te_f2(ms0); my_s[32] = nc_mqa_te_f2(ms1); \
        my_s[64] = nc_mqa_te_f2(ms2); my_s[96] = nc_mqa_te_f2(ms3); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float2 s0 = (nc_mqa_te_f2(ms0) + ot_s[0])  * sc_log2; \
        float2 s1 = (nc_mqa_te_f2(ms1) + ot_s[32]) * sc_log2; \
        float2 s2 = (nc_mqa_te_f2(ms2) + ot_s[64]) * sc_log2; \
        float2 s3 = (nc_mqa_te_f2(ms3) + ot_s[96]) * sc_log2; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float2 rm2 = max(max(s0, s1), max(s2, s3)); \
        float rm_b = max(rm2.x, rm2.y); \
        rm_b = max(rm_b, simd_shuffle_xor(rm_b, 1)); \
        rm_b = max(rm_b, simd_shuffle_xor(rm_b, 8)); \
        bool need_up = (l_cur == 0.0f) || (rm_b > m_cur); \
        float m_new = need_up ? rm_b : m_cur; \
        float2 p0 = fast::exp2(s0 - m_new), p1 = fast::exp2(s1 - m_new); \
        float2 p2 = fast::exp2(s2 - m_new), p3 = fast::exp2(s3 - m_new); \
        float2 ls2 = (p0 + p1) + (p2 + p3); \
        float ls = ls2.x + ls2.y; \
        ls += simd_shuffle_xor(ls, 1); \
        ls += simd_shuffle_xor(ls, 8); \
        if (simd_any(need_up)) { \
            float alpha = (l_cur > 0.0f) ? fast::exp2(m_cur - m_new) : 0.0f; \
            if (l_cur > 0.0f) NC_BK64_RESCALE_O(alpha); \
            l_cur = l_cur * alpha + ls; \
            m_cur = m_new; \
        } else { \
            l_cur += ls; \
        } \
        simdgroup_half8x8 mp0, mp1, mp2, mp3; \
        nc_mqa_set_h2(mp0, half2(p0)); nc_mqa_set_h2(mp1, half2(p1)); \
        nc_mqa_set_h2(mp2, half2(p2)); nc_mqa_set_h2(mp3, half2(p3)); \
        device const half *vb = v_cache + ulong(T0_END64) * 256; \
        NC_BK64_PV_S(vb, mp0, 0);  NC_BK64_PV_S(vb, mp1, 8);  \
        NC_BK64_PV_S(vb, mp2, 16); NC_BK64_PV_S(vb, mp3, 24); \
    } \
    for (uint s = (T0_END32); s < (K_END); ++s) { \
        device const half *kp = k_cache + ulong(s) * 256 + d0 + cn; \
        float dot = 0.0f; \
        dot += float(mq0.thread_elements()[0])  * float(kp[0])   + float(mq0.thread_elements()[1])  * float(kp[1]); \
        dot += float(mq1.thread_elements()[0])  * float(kp[8])   + float(mq1.thread_elements()[1])  * float(kp[9]); \
        dot += float(mq2.thread_elements()[0])  * float(kp[16])  + float(mq2.thread_elements()[1])  * float(kp[17]); \
        dot += float(mq3.thread_elements()[0])  * float(kp[24])  + float(mq3.thread_elements()[1])  * float(kp[25]); \
        dot += float(mq4.thread_elements()[0])  * float(kp[32])  + float(mq4.thread_elements()[1])  * float(kp[33]); \
        dot += float(mq5.thread_elements()[0])  * float(kp[40])  + float(mq5.thread_elements()[1])  * float(kp[41]); \
        dot += float(mq6.thread_elements()[0])  * float(kp[48])  + float(mq6.thread_elements()[1])  * float(kp[49]); \
        dot += float(mq7.thread_elements()[0])  * float(kp[56])  + float(mq7.thread_elements()[1])  * float(kp[57]); \
        dot += float(mq8.thread_elements()[0])  * float(kp[64])  + float(mq8.thread_elements()[1])  * float(kp[65]); \
        dot += float(mq9.thread_elements()[0])  * float(kp[72])  + float(mq9.thread_elements()[1])  * float(kp[73]); \
        dot += float(mq10.thread_elements()[0]) * float(kp[80])  + float(mq10.thread_elements()[1]) * float(kp[81]); \
        dot += float(mq11.thread_elements()[0]) * float(kp[88])  + float(mq11.thread_elements()[1]) * float(kp[89]); \
        dot += float(mq12.thread_elements()[0]) * float(kp[96])  + float(mq12.thread_elements()[1]) * float(kp[97]); \
        dot += float(mq13.thread_elements()[0]) * float(kp[104]) + float(mq13.thread_elements()[1]) * float(kp[105]); \
        dot += float(mq14.thread_elements()[0]) * float(kp[112]) + float(mq14.thread_elements()[1]) * float(kp[113]); \
        dot += float(mq15.thread_elements()[0]) * float(kp[120]) + float(mq15.thread_elements()[1]) * float(kp[121]); \
        dot += simd_shuffle_xor(dot, 1); \
        dot += simd_shuffle_xor(dot, 8); \
        my_s[0] = float2(dot, 0.0f); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float sc = (dot + ot_s[0].x) * sc_log2; \
        float m_new = (l_cur > 0.0f) ? max(m_cur, sc) : sc; \
        float alpha = (l_cur > 0.0f) ? fast::exp2(m_cur - m_new) : 0.0f; \
        float p = fast::exp2(sc - m_new); \
        if (l_cur > 0.0f) NC_BK64_RESCALE_O(alpha); \
        l_cur = l_cur * alpha + p; \
        m_cur = m_new; \
        device const half *vp = v_cache + ulong(s) * 256 + d0 + cn; \
        mo0.thread_elements()[0]  += p * float(vp[0]);   mo0.thread_elements()[1]  += p * float(vp[1]); \
        mo1.thread_elements()[0]  += p * float(vp[8]);   mo1.thread_elements()[1]  += p * float(vp[9]); \
        mo2.thread_elements()[0]  += p * float(vp[16]);  mo2.thread_elements()[1]  += p * float(vp[17]); \
        mo3.thread_elements()[0]  += p * float(vp[24]);  mo3.thread_elements()[1]  += p * float(vp[25]); \
        mo4.thread_elements()[0]  += p * float(vp[32]);  mo4.thread_elements()[1]  += p * float(vp[33]); \
        mo5.thread_elements()[0]  += p * float(vp[40]);  mo5.thread_elements()[1]  += p * float(vp[41]); \
        mo6.thread_elements()[0]  += p * float(vp[48]);  mo6.thread_elements()[1]  += p * float(vp[49]); \
        mo7.thread_elements()[0]  += p * float(vp[56]);  mo7.thread_elements()[1]  += p * float(vp[57]); \
        mo8.thread_elements()[0]  += p * float(vp[64]);  mo8.thread_elements()[1]  += p * float(vp[65]); \
        mo9.thread_elements()[0]  += p * float(vp[72]);  mo9.thread_elements()[1]  += p * float(vp[73]); \
        mo10.thread_elements()[0] += p * float(vp[80]);  mo10.thread_elements()[1] += p * float(vp[81]); \
        mo11.thread_elements()[0] += p * float(vp[88]);  mo11.thread_elements()[1] += p * float(vp[89]); \
        mo12.thread_elements()[0] += p * float(vp[96]);  mo12.thread_elements()[1] += p * float(vp[97]); \
        mo13.thread_elements()[0] += p * float(vp[104]); mo13.thread_elements()[1] += p * float(vp[105]); \
        mo14.thread_elements()[0] += p * float(vp[112]); mo14.thread_elements()[1] += p * float(vp[113]); \
        mo15.thread_elements()[0] += p * float(vp[120]); mo15.thread_elements()[1] += p * float(vp[121]); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

kernel void nc_mqa_attn_bk64_direct(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], T = cfg[1];
    uint tok = (T - 1u) - tgpig;
    uint sg_q = sg >> 1, sg_d = sg & 1u;
    uint h0 = sg_q * 8u, d0 = sg_d * 128u;
    uint seq_len = pos0 + tok + 1u;
    const float sc_log2 = 0.0625f * 1.4426950408889634f;
    ushort rm = nc_mqa_fm(lane), cn = nc_mqa_fn(lane);

    NC_BK64_DECL_Q_O;

    float m_cur = -1e30f, l_cur = 0.0f;
    threadgroup float2 s_exch[2 * 2 * 8 * 32];
    threadgroup float2 *my_s = s_exch + (sg_q * 2u + sg_d) * 256u + lane;
    threadgroup const float2 *ot_s = s_exch + (sg_q * 2u + (sg_d ^ 1u)) * 256u + lane;
    uint n_full64 = seq_len & ~63u;
    uint n_full32 = seq_len & ~31u;

    NC_BK64_BODY(0u, n_full64, n_full32, seq_len);

    device float *orow = out + ulong(tok) * 4096 + ulong(h0 + rm) * 256 + d0 + cn;
    float inv_l = 1.0f / l_cur;
    NC_BK64_STORE_O(orow, inv_l);
}

kernel void nc_mqa_attn_bk64_sk_part(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *part_o [[buffer(4)]],
    device float2 *part_ml [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], T = cfg[1], n_splits = cfg[2];
    uint tok = (T <= 16u) ? tgpig.x : ((T - 1u) - tgpig.x);
    uint sp = tgpig.y;
    uint sg_q = sg >> 1, sg_d = sg & 1u;
    uint h0 = sg_q * 8u, d0 = sg_d * 128u;
    uint seq_len = pos0 + tok + 1u;
    uint n_blk64 = (seq_len + 63u) >> 6u;
    uint ks = ((sp * n_blk64) / n_splits) << 6u;
    uint ke = min((((sp + 1u) * n_blk64) / n_splits) << 6u, seq_len);
    const float sc_log2 = 0.0625f * 1.4426950408889634f;
    ushort rm = nc_mqa_fm(lane), cn = nc_mqa_fn(lane);

    if (ks >= ke) {
        if (sg_d == 0 && cn == 0) {
            ulong row_id = ulong(tok * 16u + h0 + rm) * n_splits + sp;
            part_ml[row_id] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    NC_BK64_DECL_Q_O;

    float m_cur = -1e30f, l_cur = 0.0f;
    threadgroup float2 s_exch[2 * 2 * 8 * 32];
    threadgroup float2 *my_s = s_exch + (sg_q * 2u + sg_d) * 256u + lane;
    threadgroup const float2 *ot_s = s_exch + (sg_q * 2u + (sg_d ^ 1u)) * 256u + lane;
    uint n_full64 = ke & ~63u;
    uint n_full32 = ke & ~31u;

    NC_BK64_BODY(ks, n_full64, n_full32, ke);

    ulong row_id = ulong(tok * 16u + h0 + rm) * n_splits + sp;
    device float *orow = part_o + row_id * 256 + d0 + cn;
    NC_BK64_STORE_O(orow, 1.0f);
    if (sg_d == 0 && cn == 0) {
        part_ml[row_id] = float2(m_cur, l_cur);
    }
}

kernel void nc_mqa_attn_bk64_sk_comb(
    constant uint *cfg [[buffer(0)]],
    device const float *part_o [[buffer(1)]],
    device const float2 *part_ml [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint n_splits = cfg[2];
    uint h = tgpig.x, tok = tgpig.y;
    ulong base_ml = ulong(tok * 16u + h) * n_splits;

    float m_max = -INFINITY;
    for (uint s = lane; s < n_splits; s += 32u) {
        float2 ml = part_ml[base_ml + s];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    m_max = simd_max(m_max);

    float l_sum = 0.0f;
    for (uint s = lane; s < n_splits; s += 32u) {
        float2 ml = part_ml[base_ml + s];
        if (ml.y > 0.0f) l_sum += ml.y * fast::exp2(ml.x - m_max);
    }
    l_sum = simd_sum(l_sum);

    uint sg_s = sg >> 1u;
    uint half_d = sg & 1u;
    uint d_base = half_d * 128u + lane * 4u;
    float4 acc = float4(0.0f);
    for (uint s = sg_s; s < n_splits; s += 4u) {
        float2 ml = part_ml[base_ml + s];
        if (ml.y > 0.0f) {
            float w = fast::exp2(ml.x - m_max);
            acc += *(device const float4 *)(part_o + (base_ml + s) * 256u + d_base) * w;
        }
    }
    threadgroup float4 sm[4 * 64];
    sm[sg_s * 64u + half_d * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        float4 sum = sm[0 * 64u + tid] + sm[1 * 64u + tid] + sm[2 * 64u + tid] + sm[3 * 64u + tid];
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        *(device float4 *)(out + ulong(tok) * 4096u + ulong(h) * 256u + tid * 4u) = sum * inv_l;
    }
}

#define NC_BK64_TREE_TAIL(S_BEG, S_END, POS0, TMASK) \
    for (uint s = (S_BEG); s < (S_END); ++s) { \
        if (!(((TMASK) >> (s - (POS0))) & 1u)) continue; \
        device const half *kp = k_cache + ulong(s) * 256 + d0 + cn; \
        float dot = 0.0f; \
        dot += float(mq0.thread_elements()[0])  * float(kp[0])   + float(mq0.thread_elements()[1])  * float(kp[1]); \
        dot += float(mq1.thread_elements()[0])  * float(kp[8])   + float(mq1.thread_elements()[1])  * float(kp[9]); \
        dot += float(mq2.thread_elements()[0])  * float(kp[16])  + float(mq2.thread_elements()[1])  * float(kp[17]); \
        dot += float(mq3.thread_elements()[0])  * float(kp[24])  + float(mq3.thread_elements()[1])  * float(kp[25]); \
        dot += float(mq4.thread_elements()[0])  * float(kp[32])  + float(mq4.thread_elements()[1])  * float(kp[33]); \
        dot += float(mq5.thread_elements()[0])  * float(kp[40])  + float(mq5.thread_elements()[1])  * float(kp[41]); \
        dot += float(mq6.thread_elements()[0])  * float(kp[48])  + float(mq6.thread_elements()[1])  * float(kp[49]); \
        dot += float(mq7.thread_elements()[0])  * float(kp[56])  + float(mq7.thread_elements()[1])  * float(kp[57]); \
        dot += float(mq8.thread_elements()[0])  * float(kp[64])  + float(mq8.thread_elements()[1])  * float(kp[65]); \
        dot += float(mq9.thread_elements()[0])  * float(kp[72])  + float(mq9.thread_elements()[1])  * float(kp[73]); \
        dot += float(mq10.thread_elements()[0]) * float(kp[80])  + float(mq10.thread_elements()[1]) * float(kp[81]); \
        dot += float(mq11.thread_elements()[0]) * float(kp[88])  + float(mq11.thread_elements()[1]) * float(kp[89]); \
        dot += float(mq12.thread_elements()[0]) * float(kp[96])  + float(mq12.thread_elements()[1]) * float(kp[97]); \
        dot += float(mq13.thread_elements()[0]) * float(kp[104]) + float(mq13.thread_elements()[1]) * float(kp[105]); \
        dot += float(mq14.thread_elements()[0]) * float(kp[112]) + float(mq14.thread_elements()[1]) * float(kp[113]); \
        dot += float(mq15.thread_elements()[0]) * float(kp[120]) + float(mq15.thread_elements()[1]) * float(kp[121]); \
        dot += simd_shuffle_xor(dot, 1); \
        dot += simd_shuffle_xor(dot, 8); \
        my_s[0] = float2(dot, 0.0f); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float sc = (dot + ot_s[0].x) * sc_log2; \
        float m_new = (l_cur > 0.0f) ? max(m_cur, sc) : sc; \
        float alpha = (l_cur > 0.0f) ? fast::exp2(m_cur - m_new) : 0.0f; \
        float p = fast::exp2(sc - m_new); \
        if (l_cur > 0.0f) NC_BK64_RESCALE_O(alpha); \
        l_cur = l_cur * alpha + p; \
        m_cur = m_new; \
        device const half *vp = v_cache + ulong(s) * 256 + d0 + cn; \
        mo0.thread_elements()[0]  += p * float(vp[0]);   mo0.thread_elements()[1]  += p * float(vp[1]); \
        mo1.thread_elements()[0]  += p * float(vp[8]);   mo1.thread_elements()[1]  += p * float(vp[9]); \
        mo2.thread_elements()[0]  += p * float(vp[16]);  mo2.thread_elements()[1]  += p * float(vp[17]); \
        mo3.thread_elements()[0]  += p * float(vp[24]);  mo3.thread_elements()[1]  += p * float(vp[25]); \
        mo4.thread_elements()[0]  += p * float(vp[32]);  mo4.thread_elements()[1]  += p * float(vp[33]); \
        mo5.thread_elements()[0]  += p * float(vp[40]);  mo5.thread_elements()[1]  += p * float(vp[41]); \
        mo6.thread_elements()[0]  += p * float(vp[48]);  mo6.thread_elements()[1]  += p * float(vp[49]); \
        mo7.thread_elements()[0]  += p * float(vp[56]);  mo7.thread_elements()[1]  += p * float(vp[57]); \
        mo8.thread_elements()[0]  += p * float(vp[64]);  mo8.thread_elements()[1]  += p * float(vp[65]); \
        mo9.thread_elements()[0]  += p * float(vp[72]);  mo9.thread_elements()[1]  += p * float(vp[73]); \
        mo10.thread_elements()[0] += p * float(vp[80]);  mo10.thread_elements()[1] += p * float(vp[81]); \
        mo11.thread_elements()[0] += p * float(vp[88]);  mo11.thread_elements()[1] += p * float(vp[89]); \
        mo12.thread_elements()[0] += p * float(vp[96]);  mo12.thread_elements()[1] += p * float(vp[97]); \
        mo13.thread_elements()[0] += p * float(vp[104]); mo13.thread_elements()[1] += p * float(vp[105]); \
        mo14.thread_elements()[0] += p * float(vp[112]); mo14.thread_elements()[1] += p * float(vp[113]); \
        mo15.thread_elements()[0] += p * float(vp[120]); mo15.thread_elements()[1] += p * float(vp[121]); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

kernel void nc_mqa_attn_bk64_tree_direct(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint *tree_masks [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], T = cfg[1];
    uint n_tree = (cfg[3] > 0u) ? cfg[3] : T;
    uint tok = tgpig;
    uint tmask = tree_masks[tok];
    uint sg_q = sg >> 1, sg_d = sg & 1u;
    uint h0 = sg_q * 8u, d0 = sg_d * 128u;
    const float sc_log2 = 0.0625f * 1.4426950408889634f;
    ushort rm = nc_mqa_fm(lane), cn = nc_mqa_fn(lane);

    NC_BK64_DECL_Q_O;

    float m_cur = -1e30f, l_cur = 0.0f;
    threadgroup float2 s_exch[2 * 2 * 8 * 32];
    threadgroup float2 *my_s = s_exch + (sg_q * 2u + sg_d) * 256u + lane;
    threadgroup const float2 *ot_s = s_exch + (sg_q * 2u + (sg_d ^ 1u)) * 256u + lane;
    uint n_full64 = pos0 & ~63u;
    uint n_full32 = pos0 & ~31u;

    NC_BK64_BODY(0u, n_full64, n_full32, pos0);
    NC_BK64_TREE_TAIL(pos0, pos0 + n_tree, pos0, tmask);

    device float *orow = out + ulong(tok) * 4096 + ulong(h0 + rm) * 256 + d0 + cn;
    float inv_l = 1.0f / l_cur;
    NC_BK64_STORE_O(orow, inv_l);
}

kernel void nc_mqa_attn_bk64_tree_sk_part(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *part_o [[buffer(4)]],
    device float2 *part_ml [[buffer(5)]],
    constant uint *tree_masks [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], T = cfg[1], n_splits = cfg[2];
    uint n_tree = (cfg[3] > 0u) ? cfg[3] : T;
    uint tok = tgpig.x;
    uint sp = tgpig.y;
    uint tmask = tree_masks[tok];
    uint sg_q = sg >> 1, sg_d = sg & 1u;
    uint h0 = sg_q * 8u, d0 = sg_d * 128u;
    uint total_len = pos0 + n_tree;
    uint n_blk64 = (total_len + 63u) >> 6u;
    uint ks = ((sp * n_blk64) / n_splits) << 6u;
    uint ke = min((((sp + 1u) * n_blk64) / n_splits) << 6u, total_len);
    const float sc_log2 = 0.0625f * 1.4426950408889634f;
    ushort rm = nc_mqa_fm(lane), cn = nc_mqa_fn(lane);

    if (ks >= ke) {
        if (sg_d == 0 && cn == 0) {
            ulong row_id = ulong(tok * 16u + h0 + rm) * n_splits + sp;
            part_ml[row_id] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    NC_BK64_DECL_Q_O;

    float m_cur = -1e30f, l_cur = 0.0f;
    threadgroup float2 s_exch[2 * 2 * 8 * 32];
    threadgroup float2 *my_s = s_exch + (sg_q * 2u + sg_d) * 256u + lane;
    threadgroup const float2 *ot_s = s_exch + (sg_q * 2u + (sg_d ^ 1u)) * 256u + lane;

    uint pref_end = min(ke, pos0);
    if (pref_end > ks) {
        uint n_full64 = ks + ((pref_end - ks) & ~63u);
        uint n_full32 = ks + ((pref_end - ks) & ~31u);
        NC_BK64_BODY(ks, n_full64, n_full32, pref_end);
    }
    uint suf_beg = max(ks, pos0);
    if (ke > suf_beg) {
        NC_BK64_TREE_TAIL(suf_beg, ke, pos0, tmask);
    }

    ulong row_id = ulong(tok * 16u + h0 + rm) * n_splits + sp;
    device float *orow = part_o + row_id * 256 + d0 + cn;
    NC_BK64_STORE_O(orow, 1.0f);
    if (sg_d == 0 && cn == 0) {
        part_ml[row_id] = (l_cur > 0.0f) ? float2(m_cur, l_cur) : float2(-INFINITY, 0.0f);
    }
}

#undef NC_BK64_TREE_TAIL
#undef NC_BK64_DECL_Q_O
#undef NC_BK64_RESCALE_O
#undef NC_BK64_STORE_O
#undef NC_BK64_QKT_S
#undef NC_BK64_QKT_ALL
#undef NC_BK64_PV_S
#undef NC_BK64_BODY

static inline half4 nc_qkv_u4_lo(uint x) {
    ushort4 u = ushort4(x & 15u, (x >> 4u) & 15u, (x >> 8u) & 15u, (x >> 12u) & 15u) | ushort4(0x6400u);
    return as_type<half4>(u) - 1024.0h;
}

static inline half4 nc_qkv_u4_hi(uint x) {
    ushort4 u = ushort4((x >> 16u) & 15u, (x >> 20u) & 15u, (x >> 24u) & 15u, (x >> 28u) & 15u) | ushort4(0x6400u);
    return as_type<half4>(u) - 1024.0h;
}

template <uint STRIDE, uint K_OFF, uint V_OFF, int KM, int VM>
static inline void nc_qkv_write_body(
    constant uint *cfg,
    device const float *qkv,
    device void *k_data,
    device void *k_sc,
    device void *v_data,
    device void *v_sc,
    uint t,
    ushort tid)
{
    uint T = cfg[0], pos0 = cfg[1];
    if (t >= T) return;
    uint is_v = tid >> 3u, blk = tid & 7u;
    device const float4 *sp = (device const float4 *)(qkv + ulong(t) * STRIDE + (is_v ? V_OFF : K_OFF) + blk * 32u);
    float4 v[8];
    ulong tok = ulong(pos0 + t);
    int mode = is_v ? VM : KM;
    device void *dst_d = is_v ? v_data : k_data;
    device void *dst_s = is_v ? v_sc : k_sc;
    if (mode == 1) {
        float amax = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = sp[i];
            float4 a = fabs(v[i]);
            amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
        }
        ((device half *)dst_s)[tok * 8u + blk] = half(amax * 0.0625f);
        float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        device char4 *q_dst = (device char4 *)(((device char *)dst_d) + tok * 256u + blk * 32u);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) q_dst[i] = char4(clamp(int4(rint(v[i] * inv)), int4(-127), int4(127)));
    } else {
        float vmin = 1e30f, vmax = -1e30f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = sp[i];
            vmin = min(vmin, min(min(v[i].x, v[i].y), min(v[i].z, v[i].w)));
            vmax = max(vmax, max(max(v[i].x, v[i].y), max(v[i].z, v[i].w)));
        }
        float span = vmax - vmin, sc = span / 15.0f, inv = span > 0.0f ? (15.0f / span) : 0.0f;
        ((device half2 *)dst_s)[tok * 8u + blk] = half2(half(sc), half(vmin));
        device uchar *q_dst = ((device uchar *)dst_d) + tok * 128u + blk * 16u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            int4 q = clamp(int4(rint((v[i] - vmin) * inv)), int4(0), int4(15));
            q_dst[i * 2u] = uchar(q.x | (q.y << 4));
            q_dst[i * 2u + 1u] = uchar(q.z | (q.w << 4));
        }
    }
}

#define NC_DEF_QKV_WRITE(NAME, STRIDE, KOFF, VOFF, KM, VM) \
kernel void NAME(constant uint *cfg [[buffer(0)]], device const float *qkv [[buffer(1)]], device void *k_data [[buffer(2)]], device void *k_sc [[buffer(3)]], device void *v_data [[buffer(4)]], device void *v_sc [[buffer(5)]], uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) { \
    nc_qkv_write_body<STRIDE, KOFF, VOFF, KM, VM>(cfg, qkv, k_data, k_sc, v_data, v_sc, tgpig.x, tid); \
}

NC_DEF_QKV_WRITE(nc_mqa_kv_write_q8_0,    4608u, 4096u, 4352u, 1, 1)
NC_DEF_QKV_WRITE(nc_mqa_kv_write_q4a,     4608u, 4096u, 4352u, 4, 4)
NC_DEF_QKV_WRITE(nc_mqa_kv_write_q8k_q4v, 4608u, 4096u, 4352u, 1, 4)
NC_DEF_QKV_WRITE(nc_mqa_kv_only_q8_0,      512u,    0u,  256u, 1, 1)
NC_DEF_QKV_WRITE(nc_mqa_kv_only_q4a,       512u,    0u,  256u, 4, 4)
NC_DEF_QKV_WRITE(nc_mqa_kv_only_q8k_q4v,   512u,    0u,  256u, 1, 4)

template <int KM, int VM>
static inline void nc_qkv_compact_body(
    constant uint *cfg,
    device uint *k_data,
    device void *k_sc,
    device uint *v_data,
    device void *v_sc,
    ushort tid)
{
    if (tid >= 64u) return;
    constexpr uint K_U32 = (KM == 1) ? 64u : 32u;
    constexpr uint V_U32 = (VM == 1) ? 64u : 32u;
    uint pos0 = cfg[0], n_acc = cfg[1];
    uint ks[8], vs[8];
    half kh[8], vh[8];
    half2 kh2[8], vh2[8];
    for (uint j = 1u; j < n_acc; ++j) {
        ulong s = ulong(pos0 + cfg[2u + j]);
        if (tid < K_U32) ks[j] = k_data[s * K_U32 + tid];
        if (tid < V_U32) vs[j] = v_data[s * V_U32 + tid];
        if (tid < 8u) {
            if (KM == 1) kh[j] = ((device const half *)k_sc)[s * 8u + tid];
            else kh2[j] = ((device const half2 *)k_sc)[s * 8u + tid];
            if (VM == 1) vh[j] = ((device const half *)v_sc)[s * 8u + tid];
            else vh2[j] = ((device const half2 *)v_sc)[s * 8u + tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint j = 1u; j < n_acc; ++j) {
        ulong d = ulong(pos0 + j);
        if (tid < K_U32) k_data[d * K_U32 + tid] = ks[j];
        if (tid < V_U32) v_data[d * V_U32 + tid] = vs[j];
        if (tid < 8u) {
            if (KM == 1) ((device half *)k_sc)[d * 8u + tid] = kh[j];
            else ((device half2 *)k_sc)[d * 8u + tid] = kh2[j];
            if (VM == 1) ((device half *)v_sc)[d * 8u + tid] = vh[j];
            else ((device half2 *)v_sc)[d * 8u + tid] = vh2[j];
        }
    }
}

#define NC_DEF_QKV_COMPACT(NAME, KM, VM) \
kernel void NAME(constant uint *cfg [[buffer(0)]], device uint *k_data [[buffer(1)]], device void *k_sc [[buffer(2)]], device uint *v_data [[buffer(3)]], device void *v_sc [[buffer(4)]], ushort tid [[thread_index_in_threadgroup]]) { \
    nc_qkv_compact_body<KM, VM>(cfg, k_data, k_sc, v_data, v_sc, tid); \
}

NC_DEF_QKV_COMPACT(nc_mqa_kv_compact_q8_0,    1, 1)
NC_DEF_QKV_COMPACT(nc_mqa_kv_compact_q4a,     4, 4)
NC_DEF_QKV_COMPACT(nc_mqa_kv_compact_q8k_q4v, 1, 4)

template <uint NT_BLK, int MODE>
struct nc_qkv_stage {
    enum : uint {
        N_TH = NT_BLK * 128u,
        TOT_U4 = (MODE == 4) ? 128u : 256u,
        N_LD = (TOT_U4 + N_TH - 1u) / N_TH,
        SHIFT = (MODE == 4) ? 3u : 4u,
        MASK = (1u << SHIFT) - 1u
    };
    uint4 raw[N_LD];
    half2 sb[N_LD];
};

template <uint NT_BLK, int MODE>
static inline void nc_qkv_prefetch(
    thread nc_qkv_stage<NT_BLK, MODE> &st,
    device const void *data,
    device const void *sc,
    uint s_base,
    uint s_end,
    ushort tid)
{
    constexpr uint N_TH = nc_qkv_stage<NT_BLK, MODE>::N_TH;
    constexpr uint TOT_U4 = nc_qkv_stage<NT_BLK, MODE>::TOT_U4;
    constexpr uint N_LD = nc_qkv_stage<NT_BLK, MODE>::N_LD;
    constexpr uint SHIFT = nc_qkv_stage<NT_BLK, MODE>::SHIFT;
    constexpr uint MASK = nc_qkv_stage<NT_BLK, MODE>::MASK;
    #pragma unroll
    for (uint k = 0u; k < N_LD; ++k) {
        uint idx = tid + k * N_TH;
        if (TOT_U4 >= N_TH || idx < TOT_U4) {
            uint r = idx >> SHIFT;
            uint c = idx & MASK;
            uint pos = s_base + r;
            if (pos < s_end) {
                st.raw[k] = ((device const uint4 *)data)[(ulong(pos) << SHIFT) + c];
                if (MODE == 1) {
                    st.sb[k] = half2(((device const half *)sc)[ulong(pos) * 8u + (c >> 1u)], 0.0h);
                } else {
                    st.sb[k] = ((device const half2 *)sc)[ulong(pos) * 8u + c];
                }
            } else {
                st.raw[k] = uint4(0u);
                st.sb[k] = half2(0.0h);
            }
        }
    }
}

template <uint NT_BLK, int MODE>
static inline void nc_qkv_commit(
    thread const nc_qkv_stage<NT_BLK, MODE> &st,
    threadgroup uint4 (*sm)[33],
    ushort tid)
{
    constexpr uint N_TH = nc_qkv_stage<NT_BLK, MODE>::N_TH;
    constexpr uint TOT_U4 = nc_qkv_stage<NT_BLK, MODE>::TOT_U4;
    constexpr uint N_LD = nc_qkv_stage<NT_BLK, MODE>::N_LD;
    constexpr uint SHIFT = nc_qkv_stage<NT_BLK, MODE>::SHIFT;
    constexpr uint MASK = nc_qkv_stage<NT_BLK, MODE>::MASK;
    #pragma unroll
    for (uint k = 0u; k < N_LD; ++k) {
        uint idx = tid + k * N_TH;
        if (TOT_U4 >= N_TH || idx < TOT_U4) {
            uint r = idx >> SHIFT;
            uint c = idx & MASK;
            uint4 u = st.raw[k];
            if (MODE == 1) {
                half ds = st.sb[k].x;
                sm[r][c * 2u + 0u] = uint4(as_type<uint2>(half4(as_type<char4>(u.x)) * ds), as_type<uint2>(half4(as_type<char4>(u.y)) * ds));
                sm[r][c * 2u + 1u] = uint4(as_type<uint2>(half4(as_type<char4>(u.z)) * ds), as_type<uint2>(half4(as_type<char4>(u.w)) * ds));
            } else {
                half2 sb = st.sb[k];
                sm[r][c * 4u + 0u] = uint4(as_type<uint2>(fma(nc_qkv_u4_lo(u.x), sb.x, sb.y)), as_type<uint2>(fma(nc_qkv_u4_hi(u.x), sb.x, sb.y)));
                sm[r][c * 4u + 1u] = uint4(as_type<uint2>(fma(nc_qkv_u4_lo(u.y), sb.x, sb.y)), as_type<uint2>(fma(nc_qkv_u4_hi(u.y), sb.x, sb.y)));
                sm[r][c * 4u + 2u] = uint4(as_type<uint2>(fma(nc_qkv_u4_lo(u.z), sb.x, sb.y)), as_type<uint2>(fma(nc_qkv_u4_hi(u.z), sb.x, sb.y)));
                sm[r][c * 4u + 3u] = uint4(as_type<uint2>(fma(nc_qkv_u4_lo(u.w), sb.x, sb.y)), as_type<uint2>(fma(nc_qkv_u4_hi(u.w), sb.x, sb.y)));
            }
        }
    }
}

template <uint NT_BLK, int K_MODE, int V_MODE, bool TREE>
static inline void nc_qkv_sk_body(
    constant uint *cfg,
    device const float *qkv,
    device const void *k_data,
    device const void *k_sc,
    device const void *v_data,
    device const void *v_sc,
    device float2 *part_o,
    device float *part_ml,
    constant uint *tree_masks,
    threadgroup uint4 (*sk)[33],
    threadgroup uint4 (*sv)[33],
    threadgroup float (*ss)[8][17],
    uint2 tgpig,
    ushort tid,
    ushort lane,
    ushort sg)
{
    constexpr uint STRIDE_H = 33u * 8u;
    constexpr uint N_QG = NT_BLK * 2u;

    uint pos0 = cfg[0], n_splits = cfg[1], T = cfg[2];
    uint t_base = tgpig.x * NT_BLK;
    uint sp = tgpig.y;
    uint n_tree = TREE ? ((cfg[3] > 0u) ? cfg[3] : T) : min(T, t_base + NT_BLK);
    uint seq_max = pos0 + n_tree;
    uint chunk = ((seq_max + n_splits - 1u) / n_splits + 15u) & ~15u;
    uint s_beg = sp * chunk;
    uint s_end = min(seq_max, s_beg + chunk);

    uint qg = sg & (N_QG - 1u);
    uint d_half = sg / N_QG;
    uint t = t_base + (qg >> 1u);
    uint h_base = (qg & 1u) * 8u;
    ushort fm = nc_mqa_fm(lane);
    ushort fn = nc_mqa_fn(lane);
    bool t_valid = (t < T);
    uint tmask = (TREE && t_valid) ? tree_masks[t] : 0u;
    uint t_end = t_valid ? (TREE ? s_end : min(s_end, pos0 + t + 1u)) : 0u;

    if (s_beg >= s_end) {
        if (t_valid) {
            ulong sl = (ulong(t) * 16u + h_base + fm) * n_splits + sp;
            device float2 *po = part_o + sl * 128u + d_half * 64u + (fn >> 1u);
            #pragma unroll
            for (uint d = 0u; d < 16u; ++d) po[d * 4u] = float2(0.0f);
            if (d_half == 0u && fn == 0u) {
                part_ml[sl * 2u] = -1e30f;
                part_ml[sl * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    nc_qkv_stage<NT_BLK, K_MODE> k_st;
    nc_qkv_prefetch<NT_BLK, K_MODE>(k_st, k_data, k_sc, s_beg, s_end, tid);

    const float sc_log2 = 0.0625f * 1.4426950408889634f;
    const float k_div = (K_MODE == 1) ? (16.0f / 127.0f) : 1.0f;
    const float v_div = (V_MODE == 1) ? (16.0f / 127.0f) : 1.0f;

    device const float4 *qrow = (device const float4 *)(qkv + ulong(min(t, T - 1u)) * 4608u + (h_base + fm) * 256u + fn * 8u);
    half4 qh[16];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        qh[g * 4u + 0u] = half4(qrow[g * 16u + 0u] * sc_log2);
        qh[g * 4u + 1u] = half4(qrow[g * 16u + 1u] * sc_log2);
        qh[g * 4u + 2u] = half4(qrow[g * 16u + 2u] * sc_log2);
        qh[g * 4u + 3u] = half4(qrow[g * 16u + 3u] * sc_log2);
    }

    simdgroup_float8x8 om[16];
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) om[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_cur = -1e30f, l_cur = 0.0f;

    nc_qkv_commit<NT_BLK, K_MODE>(k_st, sk, tid);

    for (uint s = s_beg; s < s_end; s += 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nc_qkv_stage<NT_BLK, V_MODE> v_st;
        nc_qkv_prefetch<NT_BLK, V_MODE>(v_st, v_data, v_sc, s, s_end, tid);

        if (t_valid && s < t_end) {
            simdgroup_float8x8 sc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            uint b_off = d_half * 8u;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                half4 q0a = qh[g * 4u + 0u], q0b = qh[g * 4u + 1u];
                half4 q1a = qh[g * 4u + 2u], q1b = qh[g * 4u + 3u];
                uint4 uk0 = sk[b_off + fn][g * 8u + fm];
                uint4 uk1 = sk[b_off + fn + 1u][g * 8u + fm];
                half4 k0a = as_type<half4>(uk0.xy), k0b = as_type<half4>(uk0.zw);
                half4 k1a = as_type<half4>(uk1.xy), k1b = as_type<half4>(uk1.zw);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    simdgroup_half8x8 ma, mb;
                    ma.thread_elements()[0] = q0a[r]; ma.thread_elements()[1] = q1a[r];
                    mb.thread_elements()[0] = k0a[r]; mb.thread_elements()[1] = k1a[r];
                    simdgroup_multiply_accumulate(sc, ma, mb, sc);
                }
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    simdgroup_half8x8 ma, mb;
                    ma.thread_elements()[0] = q0b[r]; ma.thread_elements()[1] = q1b[r];
                    mb.thread_elements()[0] = k0b[r]; mb.thread_elements()[1] = k1b[r];
                    simdgroup_multiply_accumulate(sc, ma, mb, sc);
                }
            }
            ss[qg][fm][b_off + fn] = sc.thread_elements()[0];
            ss[qg][fm][b_off + fn + 1u] = sc.thread_elements()[1];
        }
        nc_qkv_commit<NT_BLK, V_MODE>(v_st, sv, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s + 16u < s_end) {
            nc_qkv_prefetch<NT_BLK, K_MODE>(k_st, k_data, k_sc, s + 16u, s_end, tid);
        }

        if (t_valid && s < t_end) {
            float s00 = ss[qg][fm][fn], s01 = ss[qg][fm][fn + 1u];
            float s10 = ss[qg][fm][8u + fn], s11 = ss[qg][fm][8u + fn + 1u];
            if (K_MODE == 1) {
                s00 *= k_div; s01 *= k_div; s10 *= k_div; s11 *= k_div;
            }
            bool b00 = true, b01 = true, b10 = true, b11 = true;
            bool need_mask = TREE ? (s + 16u > pos0) : (s + 16u > t_end);
            if (need_mask) {
                uint p00 = s + fn, p01 = s + fn + 1u, p10 = s + 8u + fn, p11 = s + 8u + fn + 1u;
                if (TREE) {
                    b00 = (p00 < s_end) && (p00 < pos0 || (((tmask >> (p00 - pos0)) & 1u) != 0u));
                    b01 = (p01 < s_end) && (p01 < pos0 || (((tmask >> (p01 - pos0)) & 1u) != 0u));
                    b10 = (p10 < s_end) && (p10 < pos0 || (((tmask >> (p10 - pos0)) & 1u) != 0u));
                    b11 = (p11 < s_end) && (p11 < pos0 || (((tmask >> (p11 - pos0)) & 1u) != 0u));
                } else {
                    b00 = (p00 < t_end);
                    b01 = (p01 < t_end);
                    b10 = (p10 < t_end);
                    b11 = (p11 < t_end);
                }
                if (!b00) s00 = -INFINITY;
                if (!b01) s01 = -INFINITY;
                if (!b10) s10 = -INFINITY;
                if (!b11) s11 = -INFINITY;
            }
            bool any_vis = !need_mask || simd_any(b00 || b01 || b10 || b11);
            if (any_vis) {
                float ml = max(max(s00, s01), max(s10, s11));
                ml = max(ml, simd_shuffle_xor(ml, 1));
                ml = max(ml, simd_shuffle_xor(ml, 8));
                float mn = (l_cur > 0.0f) ? max(m_cur, ml) : ml;
                float al = (l_cur > 0.0f) ? fast::exp2(m_cur - mn) : 0.0f;

                float p00 = b00 ? fast::exp2(s00 - mn) : 0.0f;
                float p01 = b01 ? fast::exp2(s01 - mn) : 0.0f;
                float p10 = b10 ? fast::exp2(s10 - mn) : 0.0f;
                float p11 = b11 ? fast::exp2(s11 - mn) : 0.0f;
                float lb = (p00 + p01) + (p10 + p11);
                lb += simd_shuffle_xor(lb, 1);
                lb += simd_shuffle_xor(lb, 8);
                l_cur = l_cur * al + lb;
                m_cur = mn;

                simdgroup_half8x8 pm0, pm1;
                pm0.thread_elements()[0] = half(p00); pm0.thread_elements()[1] = half(p01);
                pm1.thread_elements()[0] = half(p10); pm1.thread_elements()[1] = half(p11);

                bool do_sc = simd_any(al < 1.0f);
                threadgroup half *sv_h = (threadgroup half *)&sv[0][0] + d_half * 128u;
                #pragma unroll
                for (uint d = 0u; d < 16u; ++d) {
                    if (do_sc) {
                        om[d].thread_elements()[0] *= al;
                        om[d].thread_elements()[1] *= al;
                    }
                    simdgroup_half8x8 vb0, vb1;
                    simdgroup_load(vb0, sv_h + d * 8u, STRIDE_H, 0, false);
                    simdgroup_load(vb1, sv_h + 8u * STRIDE_H + d * 8u, STRIDE_H, 0, false);
                    simdgroup_multiply_accumulate(om[d], pm0, vb0, om[d]);
                    simdgroup_multiply_accumulate(om[d], pm1, vb1, om[d]);
                }
            }
        }
        if (s + 16u < s_end) {
            nc_qkv_commit<NT_BLK, K_MODE>(k_st, sk, tid);
        }
    }

    if (t_valid) {
        ulong sl = (ulong(t) * 16u + h_base + fm) * n_splits + sp;
        device float2 *po = part_o + sl * 128u + d_half * 64u + (fn >> 1u);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            po[d * 4u] = float2(om[d].thread_elements()[0], om[d].thread_elements()[1]) * v_div;
        }
        if (d_half == 0u && fn == 0u) {
            part_ml[sl * 2u] = (l_cur > 0.0f) ? m_cur : -1e30f;
            part_ml[sl * 2u + 1u] = l_cur;
        }
    }
}

template <int MODE>
static inline void nc_qkv_pf_load32(
    device const void *data,
    device const void *sc,
    threadgroup half *dst_base,
    uint t0,
    uint tn,
    ushort tid)
{
    uint kt = tid >> 2u;
    uint b0 = (tid & 3u) * 2u;
    threadgroup half4 *dst = (threadgroup half4 *)(dst_base + kt * 256u + b0 * 32u);
    if (kt >= tn) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) dst[i] = half4(0.0h);
        return;
    }
    ulong s = ulong(t0 + kt);
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        uint blk = b0 + p;
        threadgroup half4 *dp = dst + p * 8u;
        if (MODE == 1) {
            device const uint4 *sp = ((device const uint4 *)data) + s * 16u + blk * 2u;
            uint4 u0 = sp[0], u1 = sp[1];
            half d = ((device const half *)sc)[s * 8u + blk];
            dp[0] = half4(as_type<char4>(u0.x)) * d; dp[1] = half4(as_type<char4>(u0.y)) * d;
            dp[2] = half4(as_type<char4>(u0.z)) * d; dp[3] = half4(as_type<char4>(u0.w)) * d;
            dp[4] = half4(as_type<char4>(u1.x)) * d; dp[5] = half4(as_type<char4>(u1.y)) * d;
            dp[6] = half4(as_type<char4>(u1.z)) * d; dp[7] = half4(as_type<char4>(u1.w)) * d;
        } else {
            uint4 u = ((device const uint4 *)data)[s * 8u + blk];
            half2 sb = ((device const half2 *)sc)[s * 8u + blk];
            dp[0] = fma(nc_qkv_u4_lo(u.x), sb.x, sb.y); dp[1] = fma(nc_qkv_u4_hi(u.x), sb.x, sb.y);
            dp[2] = fma(nc_qkv_u4_lo(u.y), sb.x, sb.y); dp[3] = fma(nc_qkv_u4_hi(u.y), sb.x, sb.y);
            dp[4] = fma(nc_qkv_u4_lo(u.z), sb.x, sb.y); dp[5] = fma(nc_qkv_u4_hi(u.z), sb.x, sb.y);
            dp[6] = fma(nc_qkv_u4_lo(u.w), sb.x, sb.y); dp[7] = fma(nc_qkv_u4_hi(u.w), sb.x, sb.y);
        }
    }
}

template <int K_MODE, int V_MODE>
static inline void nc_qkv_pf_body(
    constant uint *cfg,
    device const float *qkv,
    device const void *k_data,
    device const void *k_sc,
    device const void *v_data,
    device const void *v_sc,
    device float4 *out,
    threadgroup half *skv,
    threadgroup float *s_exch,
    threadgroup half *p_mat,
    threadgroup float *row_m,
    threadgroup float *row_l,
    threadgroup float *row_alpha,
    uint qt,
    ushort tid,
    ushort sg,
    ushort lane)
{
    uint pos0 = cfg[0], T = cfg[1];
    if (qt >= T) return;
    uint seq_len = pos0 + qt + 1u;
    uint sg_q = sg >> 1u;
    uint sg_d = sg & 1u;
    uint d_sg = sg_d * 128u;

    {
        uint qr = tid >> 3u;
        uint qc = (tid & 7u) * 32u;
        device const float4 *qp = (device const float4 *)(qkv + ulong(qt) * 4608u + qr * 256u + qc);
        threadgroup half4 *sq4 = (threadgroup half4 *)(skv + qr * 256u + qc);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(qp[j]);
    }
    if (tid < 16u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 mq[16];
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
        simdgroup_load(mq[c], &skv[(sg_q * 8u) * 256u + d_sg + c * 8u], 256u);
        mo[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sc_log2 = 0.0625f * 1.4426950408889634f;
    const float k_div = (K_MODE == 1) ? (16.0f / 127.0f) : 1.0f;
    const float v_div = (V_MODE == 1) ? (16.0f / 127.0f) : 1.0f;
    const float k_sc_eff = sc_log2 * k_div;

    for (uint t0 = 0u; t0 < seq_len; t0 += 32u) {
        uint tn = min(32u, seq_len - t0);
        nc_qkv_pf_load32<K_MODE>(k_data, k_sc, skv, t0, tn, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[4];
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) ms[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, &skv[(b * 8u) * 256u + d_sg + c * 8u], 256u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ms[b], mq[c], kb, ms[b]);
            }
        }

        threadgroup float *sp_my = s_exch + (sg_d * 16u + sg_q * 8u) * 32u;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) simdgroup_store(ms[b], sp_my + b * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        nc_qkv_pf_load32<V_MODE>(v_data, v_sc, skv, t0, tn, tid);

        {
            uint r = tid >> 3u;
            uint l8 = tid & 7u;
            uint c0 = l8 * 4u;
            uint idx = r * 32u + c0;
            float v0 = (c0 + 0u < tn) ? (s_exch[idx + 0u] + s_exch[512u + idx + 0u]) * k_sc_eff : -1e30f;
            float v1 = (c0 + 1u < tn) ? (s_exch[idx + 1u] + s_exch[512u + idx + 1u]) * k_sc_eff : -1e30f;
            float v2 = (c0 + 2u < tn) ? (s_exch[idx + 2u] + s_exch[512u + idx + 2u]) * k_sc_eff : -1e30f;
            float v3 = (c0 + 3u < tn) ? (s_exch[idx + 3u] + s_exch[512u + idx + 3u]) * k_sc_eff : -1e30f;
            float rm = max(max(v0, v1), max(v2, v3));
            rm = max(rm, simd_shuffle_xor(rm, 4));
            rm = max(rm, simd_shuffle_xor(rm, 2));
            rm = max(rm, simd_shuffle_xor(rm, 1));
            float old_m = row_m[r], old_l = row_l[r];
            float rmax = max(old_m, rm);
            float alpha = (old_l > 0.0f) ? fast::exp2(old_m - rmax) : 0.0f;
            float p0 = (v0 > -1e20f) ? fast::exp2(v0 - rmax) : 0.0f;
            float p1 = (v1 > -1e20f) ? fast::exp2(v1 - rmax) : 0.0f;
            float p2 = (v2 > -1e20f) ? fast::exp2(v2 - rmax) : 0.0f;
            float p3 = (v3 > -1e20f) ? fast::exp2(v3 - rmax) : 0.0f;
            ((threadgroup half4 *)(p_mat + idx))[0] = half4(half(p0), half(p1), half(p2), half(p3));
            float ls = (p0 + p1) + (p2 + p3);
            ls += simd_shuffle_xor(ls, 4);
            ls += simd_shuffle_xor(ls, 2);
            ls += simd_shuffle_xor(ls, 1);
            if (l8 == 0u) { row_m[r] = rmax; row_l[r] = old_l * alpha + ls; row_alpha[r] = alpha; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 > 0u) {
            ushort rl = nc_mqa_fm(lane);
            float a = row_alpha[sg_q * 8u + rl];
            if (simd_any(a < 1.0f)) {
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    mo[j].thread_elements()[0] *= a;
                    mo[j].thread_elements()[1] *= a;
                }
            }
        }

        simdgroup_half8x8 pa[4];
        threadgroup const half *pm = p_mat + (sg_q * 8u) * 32u;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) simdgroup_load(pa[b], pm + b * 8u, 32u);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &skv[(b * 8u) * 256u + d_sg + j * 8u], 256u);
                simdgroup_multiply_accumulate(mo[j], pa[b], vb, mo[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *os = (threadgroup float *)skv;
    for (uint qh = 0u; qh < 2u; ++qh) {
        if (sg_q == qh) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) simdgroup_store(mo[j], os + d_sg + j * 8u, 256u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_loc = tid >> 4u;
        uint dc = tid & 15u;
        uint h = qh * 8u + r_loc;
        float lt = row_l[h];
        float inv = lt > 0.0f ? (v_div / lt) : 0.0f;
        threadgroup const float4 *src = (threadgroup const float4 *)(os + r_loc * 256u + dc * 16u);
        device float4 *dst = out + (ulong(qt) * 16u + h) * 64u + dc * 4u;
        dst[0] = src[0] * inv; dst[1] = src[1] * inv; dst[2] = src[2] * inv; dst[3] = src[3] * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define NC_DEF_QKV_SK(NAME, NT, KM, VM) \
kernel void NAME(constant uint *cfg [[buffer(0)]], device const float *qkv [[buffer(1)]], device const void *k_data [[buffer(2)]], device const void *k_sc [[buffer(3)]], device const void *v_data [[buffer(4)]], device const void *v_sc [[buffer(5)]], device float2 *part_o [[buffer(6)]], device float *part_ml [[buffer(7)]], uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 sk[16][33]; threadgroup uint4 sv[16][33]; threadgroup float ss[NT * 2][8][17]; \
    nc_qkv_sk_body<NT, KM, VM, false>(cfg, qkv, k_data, k_sc, v_data, v_sc, part_o, part_ml, nullptr, sk, sv, ss, tgpig, tid, lane, sg); \
}

#define NC_DEF_QKV_TREE_SK(NAME, NT, KM, VM) \
kernel void NAME(constant uint *cfg [[buffer(0)]], device const float *qkv [[buffer(1)]], device const void *k_data [[buffer(2)]], device const void *k_sc [[buffer(3)]], device const void *v_data [[buffer(4)]], device const void *v_sc [[buffer(5)]], device float2 *part_o [[buffer(6)]], device float *part_ml [[buffer(7)]], constant uint *tree_masks [[buffer(8)]], uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 sk[16][33]; threadgroup uint4 sv[16][33]; threadgroup float ss[NT * 2][8][17]; \
    nc_qkv_sk_body<NT, KM, VM, true>(cfg, qkv, k_data, k_sc, v_data, v_sc, part_o, part_ml, tree_masks, sk, sv, ss, tgpig, tid, lane, sg); \
}

#define NC_DEF_QKV_PF(NAME, KM, VM) \
kernel void NAME(constant uint *cfg [[buffer(0)]], device const float *qkv [[buffer(1)]], device const void *k_data [[buffer(2)]], device const void *k_sc [[buffer(3)]], device const void *v_data [[buffer(4)]], device const void *v_sc [[buffer(5)]], device float4 *out [[buffer(6)]], uint tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float4 skv_raw[1024]; threadgroup float s_exch[1024]; threadgroup half p_mat[512]; \
    threadgroup float row_m[16], row_l[16], row_alpha[16]; \
    nc_qkv_pf_body<KM, VM>(cfg, qkv, k_data, k_sc, v_data, v_sc, out, (threadgroup half *)skv_raw, s_exch, p_mat, row_m, row_l, row_alpha, tgpig, tid, sg, lane); \
}

NC_DEF_QKV_SK(nc_mqa_qkv_sk_t1_q8_0,    1, 1, 1)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t2_q8_0,    2, 1, 1)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t4_q8_0,    4, 1, 1)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t1_q4a,     1, 4, 4)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t2_q4a,     2, 4, 4)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t4_q4a,     4, 4, 4)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t1_q8k_q4v, 1, 1, 4)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t2_q8k_q4v, 2, 1, 4)
NC_DEF_QKV_SK(nc_mqa_qkv_sk_t4_q8k_q4v, 4, 1, 4)

NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t1_q8_0,    1, 1, 1)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t2_q8_0,    2, 1, 1)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t4_q8_0,    4, 1, 1)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t1_q4a,     1, 4, 4)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t2_q4a,     2, 4, 4)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t4_q4a,     4, 4, 4)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t1_q8k_q4v, 1, 1, 4)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t2_q8k_q4v, 2, 1, 4)
NC_DEF_QKV_TREE_SK(nc_mqa_qkv_tree_sk_t4_q8k_q4v, 4, 1, 4)

NC_DEF_QKV_PF(nc_mqa_qkv_pf_q8_0,    1, 1)
NC_DEF_QKV_PF(nc_mqa_qkv_pf_q4a,     4, 4)
NC_DEF_QKV_PF(nc_mqa_qkv_pf_q8k_q4v, 1, 4)

#undef NC_DEF_QKV_WRITE
#undef NC_DEF_QKV_COMPACT
#undef NC_DEF_QKV_SK
#undef NC_DEF_QKV_TREE_SK
#undef NC_DEF_QKV_PF

kernel void nc_mqa_qkv_reduce(
    constant uint *cfg [[buffer(0)]],
    device const float4 *part_o [[buffer(1)]],
    device const float *part_ml [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_splits = cfg[0];
    uint h = tgpig.x, t = tgpig.y, d_blk = tgpig.z;
    uint d4 = d_blk * 32u + lane;
    ulong base_slot = (ulong(t) * 16u + h) * n_splits;
    threadgroup float sw[256];
    float m_loc = -1e30f;
    for (uint sp = lane; sp < n_splits; sp += 32u) {
        float ls = part_ml[(base_slot + sp) * 2u + 1u];
        if (ls > 0.0f) m_loc = max(m_loc, part_ml[(base_slot + sp) * 2u + 0u]);
    }
    float mg = simd_max(m_loc);
    float l_loc = 0.0f;
    for (uint sp = lane; sp < n_splits; sp += 32u) {
        float ms = part_ml[(base_slot + sp) * 2u + 0u];
        float ls = part_ml[(base_slot + sp) * 2u + 1u];
        float w = (ls > 0.0f) ? fast::exp2(ms - mg) : 0.0f;
        sw[sp] = w;
        l_loc += ls * w;
    }
    float l_tot = simd_sum(l_loc);
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const float4 *po = part_o + base_slot * 64u + d4;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    uint sp = 0u;
    for (; sp + 3u < n_splits; sp += 4u) {
        a0 = fma(po[ulong(sp + 0u) * 64u], sw[sp + 0u], a0);
        a1 = fma(po[ulong(sp + 1u) * 64u], sw[sp + 1u], a1);
        a2 = fma(po[ulong(sp + 2u) * 64u], sw[sp + 2u], a2);
        a3 = fma(po[ulong(sp + 3u) * 64u], sw[sp + 3u], a3);
    }
    float4 acc = (a0 + a1) + (a2 + a3);
    for (; sp < n_splits; ++sp) acc = fma(po[ulong(sp) * 64u], sw[sp], acc);
    out[ulong(t) * 1024u + h * 64u + d4] = acc * inv_l;
}

kernel void nc_mqa_qkv_blk_summary_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const char *k_data [[buffer(1)]],
    device const half *k_sc [[buffer(2)]],
    device half2 *k_blk [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint b = cfg[0] + tgpig;
    uint grp = tid >> 5u;
    float mn = 1e30f, mx = -1e30f;
    ulong base_pos = ulong(b) * 64u;
    for (uint i = 0u; i < 64u; ++i) {
        ulong p = base_pos + i;
        float v = float(k_data[p * 256u + tid]) * float(k_sc[p * 8u + grp]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    const float k_div = 16.0f / 127.0f;
    k_blk[ulong(b) * 256u + tid] = half2(half(mn * k_div), half(mx * k_div));
}

kernel void nc_mqa_qkv_blk_score(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half2 *k_blk [[buffer(2)]],
    device float *blk_scores [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_sink = cfg[0], n_mid = cfg[1], T = cfg[2];
    uint mid_i = tgpig * 4u + sg;
    if (mid_i >= n_mid) return;
    uint b = n_sink + mid_i;
    device const half2 *kp = k_blk + ulong(b) * 256u + lane * 8u;
    float4 mn0 = float4(kp[0].x, kp[1].x, kp[2].x, kp[3].x);
    float4 mx0 = float4(kp[0].y, kp[1].y, kp[2].y, kp[3].y);
    float4 mn1 = float4(kp[4].x, kp[5].x, kp[6].x, kp[7].x);
    float4 mx1 = float4(kp[4].y, kp[5].y, kp[6].y, kp[7].y);
    for (uint h = 0u; h < 16u; ++h) {
        float best = -1e30f;
        for (uint t = 0u; t < T; ++t) {
            device const float4 *qp = (device const float4 *)(qkv + ulong(t) * 4608u + h * 256u + lane * 8u);
            float4 q0 = qp[0], q1 = qp[1];
            float4 s0 = max(q0 * mn0, q0 * mx0);
            float4 s1 = max(q1 * mn1, q1 * mx1);
            float d = (s0.x + s0.y + s0.z + s0.w) + (s1.x + s1.y + s1.z + s1.w);
            d = simd_sum(d);
            best = max(best, d);
        }
        if (lane == 0u) blk_scores[ulong(h) * n_mid + mid_i] = best;
    }
}

kernel void nc_mqa_qkv_blk_select(
    constant uint *cfg [[buffer(0)]],
    device const float *blk_scores [[buffer(1)]],
    device uint *blk_list [[buffer(2)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_sink = cfg[0], n_mid = cfg[1], k_top = cfg[2], n_total = cfg[3];
    uint mid_end = n_sink + n_mid;
    uint k_per_h = max(1u, k_top / 16u);
    uint n_words = (n_mid + 31u) >> 5u;
    threadgroup atomic_uint picked[256];
    threadgroup atomic_uint tg_cnt;

    if (tid < 256u) atomic_store_explicit(&picked[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *hrow = blk_scores + ulong(sg) * n_mid;
    for (uint it = 0u; it < k_per_h; ++it) {
        float best_v = -1e30f;
        uint best_i = 0xFFFFFFFFu;
        for (uint i = lane; i < n_mid; i += 32u) {
            uint w = atomic_load_explicit(&picked[i >> 5u], memory_order_relaxed);
            if (((w >> (i & 31u)) & 1u) == 0u) {
                float v = hrow[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(best_v, off);
            uint oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u && best_i < n_mid) {
            atomic_fetch_or_explicit(&picked[best_i >> 5u], 1u << (best_i & 31u), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_sink) blk_list[tid] = tid;
    for (uint w = tid; w < n_words; w += 512u) {
        uint bits = atomic_load_explicit(&picked[w], memory_order_relaxed);
        while (bits != 0u) {
            uint b = ctz(bits);
            bits &= bits - 1u;
            uint idx = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
            if (idx < k_top) blk_list[n_sink + idx] = n_sink + (w << 5u) + b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint got = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
    if (got < k_top) {
        for (uint i = tid; i < n_mid; i += 512u) {
            uint w = atomic_load_explicit(&picked[i >> 5u], memory_order_relaxed);
            if (((w >> (i & 31u)) & 1u) == 0u) {
                uint idx = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (idx < k_top) blk_list[n_sink + idx] = n_sink + i;
            }
        }
    }
    uint n_loc = n_total - mid_end;
    for (uint i = tid; i < n_loc; i += 512u) {
        blk_list[n_sink + k_top + i] = mid_end + i;
    }
}

template <bool TREE>
static inline void nc_qkv_bk64_sk_body(
    constant uint *cfg,
    device const float *qkv,
    device const void *k_data,
    device const void *k_sc,
    device const void *v_data,
    device const void *v_sc,
    device float2 *part_o,
    device float *part_ml,
    device const uint *blk_list,
    constant uint *tree_masks,
    threadgroup uint4 (*sk)[33],
    threadgroup uint4 (*sv)[33],
    threadgroup float (*ss)[8][17],
    uint2 tgpig,
    ushort tid,
    ushort lane,
    ushort sg)
{
    constexpr uint STRIDE_H = 33u * 8u;
    uint pos0 = cfg[0], n_splits = cfg[1], T = cfg[2];
    uint eff_nt = TREE ? ((cfg[3] > 0u) ? cfg[3] : T) : T;
    uint n_active = cfg[4];
    uint t = tgpig.x;
    uint sp = tgpig.y;
    uint seq_max = pos0 + eff_nt;
    uint n_total_blks = (n_active > 0u) ? n_active : ((seq_max + 63u) >> 6u);
    uint b_beg = (sp * n_total_blks) / n_splits;
    uint b_end = ((sp + 1u) * n_total_blks) / n_splits;

    uint qg = sg & 1u;
    uint d_half = sg >> 1u;
    uint h_base = qg * 8u;
    ushort fm = nc_mqa_fm(lane);
    ushort fn = nc_mqa_fn(lane);
    uint tmask = TREE ? tree_masks[t] : 0u;
    uint t_end = TREE ? seq_max : min(seq_max, pos0 + t + 1u);

    if (b_beg >= b_end) {
        ulong sl = (ulong(t) * 16u + h_base + fm) * n_splits + sp;
        device float2 *po = part_o + sl * 128u + d_half * 64u + (fn >> 1u);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) po[d * 4u] = float2(0.0f);
        if (d_half == 0u && fn == 0u) {
            part_ml[sl * 2u] = -1e30f;
            part_ml[sl * 2u + 1u] = 0.0f;
        }
        return;
    }

    const float sc_log2 = 0.0625f * 1.4426950408889634f;
    const float k_div = 16.0f / 127.0f;
    const float v_div = 16.0f / 127.0f;

    device const float4 *qrow = (device const float4 *)(qkv + ulong(t) * 4608u + (h_base + fm) * 256u + fn * 8u);
    half4 qh[16];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        qh[g * 4u + 0u] = half4(qrow[g * 16u + 0u] * sc_log2);
        qh[g * 4u + 1u] = half4(qrow[g * 16u + 1u] * sc_log2);
        qh[g * 4u + 2u] = half4(qrow[g * 16u + 2u] * sc_log2);
        qh[g * 4u + 3u] = half4(qrow[g * 16u + 3u] * sc_log2);
    }

    simdgroup_float8x8 om[16];
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) om[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_cur = -1e30f, l_cur = 0.0f;

    for (uint bi = b_beg; bi < b_end; ++bi) {
        uint blk = (n_active > 0u) ? blk_list[bi] : bi;
        uint blk_s = blk << 6u;
        uint blk_e = min(seq_max, blk_s + 64u);
        if (blk_s >= t_end) continue;

        nc_qkv_stage<1u, 1> k_st;
        nc_qkv_prefetch<1u, 1>(k_st, k_data, k_sc, blk_s, blk_e, tid);
        nc_qkv_commit<1u, 1>(k_st, sk, tid);

        for (uint s = blk_s; s < blk_e; s += 16u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            nc_qkv_stage<1u, 1> v_st;
            nc_qkv_prefetch<1u, 1>(v_st, v_data, v_sc, s, blk_e, tid);

            if (s < t_end) {
                simdgroup_float8x8 sc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                uint b_off = d_half * 8u;
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    half4 q0a = qh[g * 4u + 0u], q0b = qh[g * 4u + 1u];
                    half4 q1a = qh[g * 4u + 2u], q1b = qh[g * 4u + 3u];
                    uint4 uk0 = sk[b_off + fn][g * 8u + fm];
                    uint4 uk1 = sk[b_off + fn + 1u][g * 8u + fm];
                    half4 k0a = as_type<half4>(uk0.xy), k0b = as_type<half4>(uk0.zw);
                    half4 k1a = as_type<half4>(uk1.xy), k1b = as_type<half4>(uk1.zw);
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        simdgroup_half8x8 ma, mb;
                        ma.thread_elements()[0] = q0a[r]; ma.thread_elements()[1] = q1a[r];
                        mb.thread_elements()[0] = k0a[r]; mb.thread_elements()[1] = k1a[r];
                        simdgroup_multiply_accumulate(sc, ma, mb, sc);
                    }
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        simdgroup_half8x8 ma, mb;
                        ma.thread_elements()[0] = q0b[r]; ma.thread_elements()[1] = q1b[r];
                        mb.thread_elements()[0] = k0b[r]; mb.thread_elements()[1] = k1b[r];
                        simdgroup_multiply_accumulate(sc, ma, mb, sc);
                    }
                }
                ss[qg][fm][b_off + fn] = sc.thread_elements()[0];
                ss[qg][fm][b_off + fn + 1u] = sc.thread_elements()[1];
            }
            nc_qkv_commit<1u, 1>(v_st, sv, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (s + 16u < blk_e) {
                nc_qkv_prefetch<1u, 1>(k_st, k_data, k_sc, s + 16u, blk_e, tid);
            }

            if (s < t_end) {
                float s00 = ss[qg][fm][fn] * k_div, s01 = ss[qg][fm][fn + 1u] * k_div;
                float s10 = ss[qg][fm][8u + fn] * k_div, s11 = ss[qg][fm][8u + fn + 1u] * k_div;
                bool b00 = true, b01 = true, b10 = true, b11 = true;
                bool need_mask = TREE ? (s + 16u > pos0) : (s + 16u > t_end);
                if (need_mask) {
                    uint p00 = s + fn, p01 = s + fn + 1u, p10 = s + 8u + fn, p11 = s + 8u + fn + 1u;
                    if (TREE) {
                        b00 = (p00 < blk_e) && (p00 < pos0 || (((tmask >> (p00 - pos0)) & 1u) != 0u));
                        b01 = (p01 < blk_e) && (p01 < pos0 || (((tmask >> (p01 - pos0)) & 1u) != 0u));
                        b10 = (p10 < blk_e) && (p10 < pos0 || (((tmask >> (p10 - pos0)) & 1u) != 0u));
                        b11 = (p11 < blk_e) && (p11 < pos0 || (((tmask >> (p11 - pos0)) & 1u) != 0u));
                    } else {
                        b00 = (p00 < t_end);
                        b01 = (p01 < t_end);
                        b10 = (p10 < t_end);
                        b11 = (p11 < t_end);
                    }
                    if (!b00) s00 = -INFINITY;
                    if (!b01) s01 = -INFINITY;
                    if (!b10) s10 = -INFINITY;
                    if (!b11) s11 = -INFINITY;
                }
                bool any_vis = !need_mask || simd_any(b00 || b01 || b10 || b11);
                if (any_vis) {
                    float ml = max(max(s00, s01), max(s10, s11));
                    ml = max(ml, simd_shuffle_xor(ml, 1));
                    ml = max(ml, simd_shuffle_xor(ml, 8));
                    float mn = (l_cur > 0.0f) ? max(m_cur, ml) : ml;
                    float al = (l_cur > 0.0f) ? fast::exp2(m_cur - mn) : 0.0f;

                    float p00 = b00 ? fast::exp2(s00 - mn) : 0.0f;
                    float p01 = b01 ? fast::exp2(s01 - mn) : 0.0f;
                    float p10 = b10 ? fast::exp2(s10 - mn) : 0.0f;
                    float p11 = b11 ? fast::exp2(s11 - mn) : 0.0f;
                    float lb = (p00 + p01) + (p10 + p11);
                    lb += simd_shuffle_xor(lb, 1);
                    lb += simd_shuffle_xor(lb, 8);
                    l_cur = l_cur * al + lb;
                    m_cur = mn;

                    simdgroup_half8x8 pm0, pm1;
                    pm0.thread_elements()[0] = half(p00); pm0.thread_elements()[1] = half(p01);
                    pm1.thread_elements()[0] = half(p10); pm1.thread_elements()[1] = half(p11);

                    bool do_sc = simd_any(al < 1.0f);
                    threadgroup half *sv_h = (threadgroup half *)&sv[0][0] + d_half * 128u;
                    #pragma unroll
                    for (uint d = 0u; d < 16u; ++d) {
                        if (do_sc) {
                            om[d].thread_elements()[0] *= al;
                            om[d].thread_elements()[1] *= al;
                        }
                        simdgroup_half8x8 vb0, vb1;
                        simdgroup_load(vb0, sv_h + d * 8u, STRIDE_H, 0, false);
                        simdgroup_load(vb1, sv_h + 8u * STRIDE_H + d * 8u, STRIDE_H, 0, false);
                        simdgroup_multiply_accumulate(om[d], pm0, vb0, om[d]);
                        simdgroup_multiply_accumulate(om[d], pm1, vb1, om[d]);
                    }
                }
            }
            if (s + 16u < blk_e) {
                nc_qkv_commit<1u, 1>(k_st, sk, tid);
            }
        }
    }

    ulong sl = (ulong(t) * 16u + h_base + fm) * n_splits + sp;
    device float2 *po = part_o + sl * 128u + d_half * 64u + (fn >> 1u);
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) {
        po[d * 4u] = float2(om[d].thread_elements()[0], om[d].thread_elements()[1]) * v_div;
    }
    if (d_half == 0u && fn == 0u) {
        part_ml[sl * 2u] = (l_cur > 0.0f) ? m_cur : -1e30f;
        part_ml[sl * 2u + 1u] = l_cur;
    }
}

kernel void nc_mqa_qkv_bk64_sk_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const void *k_data [[buffer(2)]],
    device const void *k_sc [[buffer(3)]],
    device const void *v_data [[buffer(4)]],
    device const void *v_sc [[buffer(5)]],
    device float2 *part_o [[buffer(6)]],
    device float *part_ml [[buffer(7)]],
    device const uint *blk_list [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 sk[16][33];
    threadgroup uint4 sv[16][33];
    threadgroup float ss[2][8][17];
    nc_qkv_bk64_sk_body<false>(cfg, qkv, k_data, k_sc, v_data, v_sc, part_o, part_ml, blk_list, nullptr, sk, sv, ss, tgpig, tid, lane, sg);
}

kernel void nc_mqa_qkv_bk64_tree_sk_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const void *k_data [[buffer(2)]],
    device const void *k_sc [[buffer(3)]],
    device const void *v_data [[buffer(4)]],
    device const void *v_sc [[buffer(5)]],
    device float2 *part_o [[buffer(6)]],
    device float *part_ml [[buffer(7)]],
    device const uint *blk_list [[buffer(8)]],
    constant uint *tree_masks [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 sk[16][33];
    threadgroup uint4 sv[16][33];
    threadgroup float ss[2][8][17];
    nc_qkv_bk64_sk_body<true>(cfg, qkv, k_data, k_sc, v_data, v_sc, part_o, part_ml, blk_list, tree_masks, sk, sv, ss, tgpig, tid, lane, sg);
}

kernel void nc_moe_router_top10(
    constant uint *cfg [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device int *topk_ids [[buffer(3)]],
    device float *topk_w [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint t = tgpig;
    uint E = cfg[0];
    device const float *lp = logits + ulong(t) * E;
    float s0 = nc_sigmoid(lp[tid]);
    float s1 = nc_sigmoid(lp[tid + 128]);
    float s2 = nc_sigmoid(lp[tid + 256]);
    float s3 = nc_sigmoid(lp[tid + 384]);
    float k0 = s0 + bias[tid];
    float k1 = s1 + bias[tid + 128];
    float k2 = s2 + bias[tid + 256];
    float k3 = s3 + bias[tid + 384];

    threadgroup float sg_v[4];
    threadgroup float sg_s[4];
    threadgroup int sg_e[4];
    threadgroup int win_e;
    threadgroup float out_w[10];
    threadgroup int out_id[10];

    for (uint k = 0; k < 10; ++k) {
        float bv = k0, bs = s0; int be = int(tid);
        if (k1 > bv) { bv = k1; bs = s1; be = int(tid + 128); }
        if (k2 > bv) { bv = k2; bs = s2; be = int(tid + 256); }
        if (k3 > bv) { bv = k3; bs = s3; be = int(tid + 384); }

        float smax = simd_max(bv);
        uint mask = (uint)((simd_vote::vote_t)simd_ballot(bv == smax));
        uint wl = ctz(mask);
        int we = simd_broadcast(be, wl);
        float ws = simd_broadcast(bs, wl);
        if (lane == 0) { sg_v[sg] = smax; sg_e[sg] = we; sg_s[sg] = ws; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float fv = sg_v[0], fs = sg_s[0]; int fe = sg_e[0];
            for (uint i = 1; i < 4; ++i) {
                if (sg_v[i] > fv || (sg_v[i] == fv && sg_e[i] < fe)) {
                    fv = sg_v[i]; fs = sg_s[i]; fe = sg_e[i];
                }
            }
            win_e = fe;
            out_id[k] = fe;
            out_w[k] = fs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int w = win_e;
        if (int(tid) == w) k0 = -1e30f;
        else if (int(tid + 128) == w) k1 = -1e30f;
        else if (int(tid + 256) == w) k2 = -1e30f;
        else if (int(tid + 384) == w) k3 = -1e30f;
    }

    if (tid == 0) {
        float sum_w = 0.0f;
        for (uint k = 0; k < 10; ++k) sum_w += out_w[k];
        float scale = sum_w > 0.0f ? (3.16f / sum_w) : 0.0f;
        for (uint k = 0; k < 10; ++k) {
            topk_ids[ulong(t) * 10 + k] = out_id[k];
            topk_w[ulong(t) * 10 + k] = out_w[k] * scale;
        }
    }
}

kernel void nc_moe_mxfp4_w1_relu2(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const int *topk_ids [[buffer(2)]],
    device const float *lat_in [[buffer(3)]],
    device half *moe_hid [[buffer(4)]],
    device const uchar *s0 [[buffer(5)]],
    device const uchar *s1 [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tgpig.x * 4u + sg) * 2u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    uint N = cfg[0];
    if (row0 >= N) return;

    int eid = topk_ids[ulong(tok) * 10u + slot];
    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w1_shard == 0 ? s0 : s1) + ed.w1_off;
    device const uchar *sb = (ed.w1s_shard == 0 ? s0 : s1) + ed.w1s_off;
    device const float *xp = lat_in + ulong(tok) * 768u;

    uint ib = lane >> 2u;
    uint iq = lane & 3u;
    uint boff = ib * 16u + iq * 4u;

    float2 xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, xc0, xc1, xc2, xc3;
    {
        uint ko = ib * 32u + iq * 8u;
        float4 u0 = *(device const float4 *)(xp + ko);
        float4 u1 = *(device const float4 *)(xp + ko + 4u);
        xa0 = float2(u0.x, u1.x); xa1 = float2(u0.y, u1.y);
        xa2 = float2(u0.z, u1.z); xa3 = float2(u0.w, u1.w);
    }
    {
        uint ko = (ib + 8u) * 32u + iq * 8u;
        float4 u0 = *(device const float4 *)(xp + ko);
        float4 u1 = *(device const float4 *)(xp + ko + 4u);
        xb0 = float2(u0.x, u1.x); xb1 = float2(u0.y, u1.y);
        xb2 = float2(u0.z, u1.z); xb3 = float2(u0.w, u1.w);
    }
    {
        uint ko = (ib + 16u) * 32u + iq * 8u;
        float4 u0 = *(device const float4 *)(xp + ko);
        float4 u1 = *(device const float4 *)(xp + ko + 4u);
        xc0 = float2(u0.x, u1.x); xc1 = float2(u0.y, u1.y);
        xc2 = float2(u0.z, u1.z); xc3 = float2(u0.w, u1.w);
    }

    device const uchar *wr0 = wb + ulong(row0) * 384u;
    device const uchar *wr1 = wr0 + 384u;
    device const uchar *sr0 = sb + ulong(row0) * 24u;
    device const uchar *sr1 = sr0 + 24u;

    float a0 = nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr0 + boff), xa0, xa1, xa2, xa3) * e8m0_to_f32_p14(sr0[ib])
             + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr0 + 128u + boff), xb0, xb1, xb2, xb3) * e8m0_to_f32_p14(sr0[ib + 8u])
             + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr0 + 256u + boff), xc0, xc1, xc2, xc3) * e8m0_to_f32_p14(sr0[ib + 16u]);
    float a1 = nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr1 + boff), xa0, xa1, xa2, xa3) * e8m0_to_f32_p14(sr1[ib])
             + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr1 + 128u + boff), xb0, xb1, xb2, xb3) * e8m0_to_f32_p14(sr1[ib + 8u])
             + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr1 + 256u + boff), xc0, xc1, xc2, xc3) * e8m0_to_f32_p14(sr1[ib + 16u]);

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        ulong dst = (ulong(tok) * 10u + slot) * 4096u + row0;
        moe_hid[dst + 0u] = half(nc_clamped_relu2(a0));
        moe_hid[dst + 1u] = half(nc_clamped_relu2(a1));
    }
}

kernel void nc_moe_mxfp4_w2_split(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const int *topk_ids [[buffer(2)]],
    device const float *topk_w [[buffer(3)]],
    device const half *moe_hid [[buffer(4)]],
    device float *pair_out [[buffer(5)]],
    device const uchar *s0 [[buffer(6)]],
    device const uchar *s1 [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tgpig.x * 4u + sg) * 2u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    uint N = cfg[0];
    if (row0 >= N) return;

    int eid = topk_ids[ulong(tok) * 10u + slot];
    float tw = topk_w[ulong(tok) * 10u + slot];
    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w2_shard == 0 ? s0 : s1) + ed.w2_off;
    device const uchar *sb = (ed.w2s_shard == 0 ? s0 : s1) + ed.w2s_off;
    device const half4 *xp = (device const half4 *)(moe_hid + (ulong(tok) * 10u + slot) * 4096u);

    device const uchar *w0 = wb + ulong(row0) * 2048u;
    device const uchar *w1 = w0 + 2048u;
    device const uchar *sc0 = sb + ulong(row0) * 128u;
    device const uchar *sc1 = sc0 + 128u;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < 128u; b += 32u) {
        uint x4o = b * 8u;
        float4 h0 = float4(xp[x4o + 0u]), h1 = float4(xp[x4o + 1u]);
        float4 h2 = float4(xp[x4o + 2u]), h3 = float4(xp[x4o + 3u]);
        float4 h4 = float4(xp[x4o + 4u]), h5 = float4(xp[x4o + 5u]);
        float4 h6 = float4(xp[x4o + 6u]), h7 = float4(xp[x4o + 7u]);
        float2 xa0 = float2(h0.x, h1.x), xa1 = float2(h0.y, h1.y), xa2 = float2(h0.z, h1.z), xa3 = float2(h0.w, h1.w);
        float2 xb0 = float2(h2.x, h3.x), xb1 = float2(h2.y, h3.y), xb2 = float2(h2.z, h3.z), xb3 = float2(h2.w, h3.w);
        float2 xc0 = float2(h4.x, h5.x), xc1 = float2(h4.y, h5.y), xc2 = float2(h4.z, h5.z), xc3 = float2(h4.w, h5.w);
        float2 xd0 = float2(h6.x, h7.x), xd1 = float2(h6.y, h7.y), xd2 = float2(h6.z, h7.z), xd3 = float2(h6.w, h7.w);
        uint4 q0 = nc_ld_u128_a2(w0 + b * 16u);
        uint4 q1 = nc_ld_u128_a2(w1 + b * 16u);
        a0 += (nc_e2m1_dot8_bitf(q0.x, xa0, xa1, xa2, xa3)
             + nc_e2m1_dot8_bitf(q0.y, xb0, xb1, xb2, xb3)
             + nc_e2m1_dot8_bitf(q0.z, xc0, xc1, xc2, xc3)
             + nc_e2m1_dot8_bitf(q0.w, xd0, xd1, xd2, xd3)) * e8m0_to_f32_p14(sc0[b]);
        a1 += (nc_e2m1_dot8_bitf(q1.x, xa0, xa1, xa2, xa3)
             + nc_e2m1_dot8_bitf(q1.y, xb0, xb1, xb2, xb3)
             + nc_e2m1_dot8_bitf(q1.z, xc0, xc1, xc2, xc3)
             + nc_e2m1_dot8_bitf(q1.w, xd0, xd1, xd2, xd3)) * e8m0_to_f32_p14(sc1[b]);
    }
    a0 = simd_sum(a0) * tw;
    a1 = simd_sum(a1) * tw;
    if (lane == 0) {
        ulong dst = (ulong(tok) * 10u + slot) * 768u + row0;
        pair_out[dst + 0u] = a0;
        pair_out[dst + 1u] = a1;
    }
}

struct nc_small_exp {
    uint exp_id;
    uint count;
    uint p[8];
};

kernel void nc_moe_router_group_small(
    constant uint *cfg [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device int *topk_ids [[buffer(3)]],
    device float *topk_w [[buffer(4)]],
    device nc_small_exp *groups [[buffer(5)]],
    device uint *ind_w1 [[buffer(6)]],
    device uint *ind_w2 [[buffer(7)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint E = cfg[0], T = cfg[1];
    float b0 = bias[tid];
    float b1 = bias[tid + 128];
    float b2 = bias[tid + 256];
    float b3 = bias[tid + 384];

    threadgroup short exp_to_u[512];
    exp_to_u[tid] = -1;
    exp_to_u[tid + 128] = -1;
    exp_to_u[tid + 256] = -1;
    exp_to_u[tid + 384] = -1;

    threadgroup float sg_v[4];
    threadgroup float sg_s[4];
    threadgroup int sg_e[4];
    threadgroup int win_e;
    threadgroup float out_w[10];
    threadgroup int out_id[10];
    threadgroup uint tg_U;
    if (tid == 0) tg_U = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < T; ++t) {
        device const float *lp = logits + ulong(t) * E;
        float s0 = nc_sigmoid(lp[tid]);
        float s1 = nc_sigmoid(lp[tid + 128]);
        float s2 = nc_sigmoid(lp[tid + 256]);
        float s3 = nc_sigmoid(lp[tid + 384]);
        float k0 = s0 + b0;
        float k1 = s1 + b1;
        float k2 = s2 + b2;
        float k3 = s3 + b3;

        for (uint k = 0; k < 10; ++k) {
            float bv = k0, bs = s0; int be = int(tid);
            if (k1 > bv) { bv = k1; bs = s1; be = int(tid + 128); }
            if (k2 > bv) { bv = k2; bs = s2; be = int(tid + 256); }
            if (k3 > bv) { bv = k3; bs = s3; be = int(tid + 384); }

            float smax = simd_max(bv);
            uint mask = (uint)((simd_vote::vote_t)simd_ballot(bv == smax));
            uint wl = ctz(mask);
            int we = simd_broadcast(be, wl);
            float ws = simd_broadcast(bs, wl);
            if (lane == 0) { sg_v[sg] = smax; sg_e[sg] = we; sg_s[sg] = ws; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                float fv = sg_v[0], fs = sg_s[0]; int fe = sg_e[0];
                for (uint i = 1; i < 4; ++i) {
                    if (sg_v[i] > fv || (sg_v[i] == fv && sg_e[i] < fe)) {
                        fv = sg_v[i]; fs = sg_s[i]; fe = sg_e[i];
                    }
                }
                win_e = fe;
                out_id[k] = fe;
                out_w[k] = fs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int w = win_e;
            if (int(tid) == w) k0 = -1e30f;
            else if (int(tid + 128) == w) k1 = -1e30f;
            else if (int(tid + 256) == w) k2 = -1e30f;
            else if (int(tid + 384) == w) k3 = -1e30f;
        }

        if (tid == 0) {
            float sum_w = 0.0f;
            for (uint k = 0; k < 10; ++k) sum_w += out_w[k];
            float scale = sum_w > 0.0f ? (3.16f / sum_w) : 0.0f;
            uint U = tg_U;
            for (uint k = 0; k < 10; ++k) {
                uint p = t * 10 + k;
                int e = out_id[k];
                topk_ids[p] = e;
                topk_w[p] = out_w[k] * scale;
                short u = exp_to_u[e];
                if (u < 0 || groups[u].count >= 8u) {
                    u = short(U++);
                    exp_to_u[e] = u;
                    groups[u].exp_id = uint(e);
                    groups[u].count = 1;
                    groups[u].p[0] = p;
                    for (uint j = 1u; j < 8u; ++j) groups[u].p[j] = 0u;
                } else {
                    uint c = groups[u].count;
                    groups[u].p[c] = p;
                    groups[u].count = c + 1u;
                }
            }
            tg_U = U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        ind_w1[0] = cfg[2];
        ind_w1[1] = tg_U;
        ind_w1[2] = 1;
        ind_w2[0] = cfg[3];
        ind_w2[1] = tg_U;
        ind_w2[2] = 1;
    }
}

kernel void nc_moe_group_small(
    constant uint *cfg [[buffer(0)]],
    device const int *topk_ids [[buffer(1)]],
    device nc_small_exp *groups [[buffer(2)]],
    device uint *ind_w1 [[buffer(3)]],
    device uint *ind_w2 [[buffer(4)]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint n_pairs = cfg[0];
    threadgroup short exp_to_u[512];
    exp_to_u[tid] = -1;
    exp_to_u[tid + 256] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint U = 0;
        for (uint p = 0; p < n_pairs; ++p) {
            int e = topk_ids[p];
            short u = exp_to_u[e];
            if (u < 0 || groups[u].count >= 8u) {
                u = short(U++);
                exp_to_u[e] = u;
                groups[u].exp_id = uint(e);
                groups[u].count = 1;
                groups[u].p[0] = p;
                for (uint k = 1u; k < 8u; ++k) groups[u].p[k] = 0u;
            } else {
                uint c = groups[u].count;
                groups[u].p[c] = p;
                groups[u].count = c + 1u;
            }
        }
        ind_w1[0] = cfg[1];
        ind_w1[1] = U;
        ind_w1[2] = 1;
        ind_w2[0] = cfg[2];
        ind_w2[1] = U;
        ind_w2[2] = 1;
    }
}

kernel void nc_moe_mxfp4_w1_multi(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const nc_small_exp *groups [[buffer(2)]],
    device const float *lat_in [[buffer(3)]],
    device half *moe_hid [[buffer(4)]],
    device const uchar *s0 [[buffer(5)]],
    device const uchar *s1 [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint r_base = (tgpig.x * 4u + sg) * 16u;
    uint N = cfg[0];
    if (r_base >= N) return;

    nc_small_exp g = groups[tgpig.y];
    uint cnt = g.count;
    nc_expert_desc ed = descs[g.exp_id];
    device const uchar *wb = (ed.w1_shard == 0 ? s0 : s1) + ed.w1_off;
    device const uchar *sb = (ed.w1s_shard == 0 ? s0 : s1) + ed.w1s_off;

    if (cnt == 1u) {
        device const float *xp = lat_in + ulong(g.p[0] / 10u) * 768u;
        uint ib = lane >> 2u, iq = lane & 3u, boff = ib * 16u + iq * 4u;
        float2 xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, xc0, xc1, xc2, xc3;
        {
            uint ko = ib * 32u + iq * 8u;
            float4 u0 = *(device const float4 *)(xp + ko);
            float4 u1 = *(device const float4 *)(xp + ko + 4u);
            xa0 = float2(u0.x, u1.x); xa1 = float2(u0.y, u1.y);
            xa2 = float2(u0.z, u1.z); xa3 = float2(u0.w, u1.w);
        }
        {
            uint ko = (ib + 8u) * 32u + iq * 8u;
            float4 u0 = *(device const float4 *)(xp + ko);
            float4 u1 = *(device const float4 *)(xp + ko + 4u);
            xb0 = float2(u0.x, u1.x); xb1 = float2(u0.y, u1.y);
            xb2 = float2(u0.z, u1.z); xb3 = float2(u0.w, u1.w);
        }
        {
            uint ko = (ib + 16u) * 32u + iq * 8u;
            float4 u0 = *(device const float4 *)(xp + ko);
            float4 u1 = *(device const float4 *)(xp + ko + 4u);
            xc0 = float2(u0.x, u1.x); xc1 = float2(u0.y, u1.y);
            xc2 = float2(u0.z, u1.z); xc3 = float2(u0.w, u1.w);
        }
        ulong dst = ulong(g.p[0]) * 4096u + r_base;
        for (uint r = 0u; r < 16u; r += 2u) {
            uint rr0 = r_base + r;
            device const uchar *wr0 = wb + ulong(rr0) * 384u;
            device const uchar *wr1 = wr0 + 384u;
            device const uchar *sr0 = sb + ulong(rr0) * 24u;
            device const uchar *sr1 = sr0 + 24u;
            float a0 = nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr0 + boff), xa0, xa1, xa2, xa3) * e8m0_to_f32_p14(sr0[ib])
                     + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr0 + 128u + boff), xb0, xb1, xb2, xb3) * e8m0_to_f32_p14(sr0[ib + 8u])
                     + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr0 + 256u + boff), xc0, xc1, xc2, xc3) * e8m0_to_f32_p14(sr0[ib + 16u]);
            float a1 = nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr1 + boff), xa0, xa1, xa2, xa3) * e8m0_to_f32_p14(sr1[ib])
                     + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr1 + 128u + boff), xb0, xb1, xb2, xb3) * e8m0_to_f32_p14(sr1[ib + 8u])
                     + nc_e2m1_dot8_bitf(nc_ld_u32_a2(wr1 + 256u + boff), xc0, xc1, xc2, xc3) * e8m0_to_f32_p14(sr1[ib + 16u]);
            a0 = simd_sum(a0);
            a1 = simd_sum(a1);
            if (lane == 0) {
                moe_hid[dst + r] = half(nc_clamped_relu2(a0));
                moe_hid[dst + r + 1u] = half(nc_clamped_relu2(a1));
            }
        }
        return;
    }

    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u, cc_x = fr >> 1u, p_x = fr & 1u;
    uint row0 = r_base + fr, row1 = row0 + 8u;
    device const uchar *wb0 = wb + ulong(row0) * 384u;
    device const uchar *wb1 = wb + ulong(row1) * 384u;
    device const uchar *sb0 = sb + ulong(row0) * 24u;
    device const uchar *sb1 = sb + ulong(row1) * 24u;
    uint t_a = (fc < cnt) ? (g.p[fc] / 10u) : 0u;
    uint t_b = (fc + 1u < cnt) ? (g.p[fc + 1u] / 10u) : 0u;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ch = 0u; ch < 12u; ++ch) {
        uint ko = ch * 64u + cc_x * 16u + p_x * 4u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
        if (fc < cnt) {
            device const float *xp = lat_in + ulong(t_a) * 768u + ko;
            a0 = half4(*(device const float4 *)xp);
            a1 = half4(*(device const float4 *)(xp + 8u));
        }
        if (fc + 1u < cnt) {
            device const float *xp = lat_in + ulong(t_b) * 768u + ko;
            b0 = half4(*(device const float4 *)xp);
            b1 = half4(*(device const float4 *)(xp + 8u));
        }
        simdgroup_half8x8 Xm[8];
        Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
        Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
        Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
        Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
        Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
        Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
        Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
        Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
        uint wbo = ch * 32u + cc * 8u, soff = ch * 2u + (cc >> 1u);
        nc_mxfp4_nosmem_mma8_h(nc_ld_u64_a2(wb0 + wbo), e8m0_to_h16_p14(sb0[soff]), Xm, mc0);
        nc_mxfp4_nosmem_mma8_h(nc_ld_u64_a2(wb1 + wbo), e8m0_to_h16_p14(sb1[soff]), Xm, mc1);
    }
    if (fc < cnt) {
        moe_hid[ulong(g.p[fc]) * 4096u + row0] = half(nc_clamped_relu2(mc0.thread_elements()[0]));
        moe_hid[ulong(g.p[fc]) * 4096u + row1] = half(nc_clamped_relu2(mc1.thread_elements()[0]));
    }
    if (fc + 1u < cnt) {
        moe_hid[ulong(g.p[fc + 1u]) * 4096u + row0] = half(nc_clamped_relu2(mc0.thread_elements()[1]));
        moe_hid[ulong(g.p[fc + 1u]) * 4096u + row1] = half(nc_clamped_relu2(mc1.thread_elements()[1]));
    }
}

kernel void nc_moe_mxfp4_w2_multi(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const nc_small_exp *groups [[buffer(2)]],
    device const float *topk_w [[buffer(3)]],
    device const half *moe_hid [[buffer(4)]],
    device float *pair_out [[buffer(5)]],
    device const uchar *s0 [[buffer(6)]],
    device const uchar *s1 [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint r_tg = tgpig.x * 16u;
    uint N = cfg[0];
    if (r_tg >= N) return;

    nc_small_exp g = groups[tgpig.y];
    uint cnt = g.count;
    nc_expert_desc ed = descs[g.exp_id];
    device const uchar *wb = (ed.w2_shard == 0 ? s0 : s1) + ed.w2_off;
    device const uchar *sb = (ed.w2s_shard == 0 ? s0 : s1) + ed.w2s_off;

    if (cnt == 1u) {
        uint row0 = r_tg + sg * 4u;
        uint p0 = g.p[0];
        float tw = topk_w[p0];
        device const half4 *xp = (device const half4 *)(moe_hid + ulong(p0) * 4096u);
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint rr = row0 + pass * 2u;
            device const uchar *w0 = wb + ulong(rr) * 2048u;
            device const uchar *w1 = w0 + 2048u;
            device const uchar *sc0 = sb + ulong(rr) * 128u;
            device const uchar *sc1 = sc0 + 128u;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint b = lane; b < 128u; b += 32u) {
                uint x4o = b * 8u;
                float4 h0 = float4(xp[x4o + 0u]), h1 = float4(xp[x4o + 1u]);
                float4 h2 = float4(xp[x4o + 2u]), h3 = float4(xp[x4o + 3u]);
                float4 h4 = float4(xp[x4o + 4u]), h5 = float4(xp[x4o + 5u]);
                float4 h6 = float4(xp[x4o + 6u]), h7 = float4(xp[x4o + 7u]);
                float2 xa0 = float2(h0.x, h1.x), xa1 = float2(h0.y, h1.y), xa2 = float2(h0.z, h1.z), xa3 = float2(h0.w, h1.w);
                float2 xb0 = float2(h2.x, h3.x), xb1 = float2(h2.y, h3.y), xb2 = float2(h2.z, h3.z), xb3 = float2(h2.w, h3.w);
                float2 xc0 = float2(h4.x, h5.x), xc1 = float2(h4.y, h5.y), xc2 = float2(h4.z, h5.z), xc3 = float2(h4.w, h5.w);
                float2 xd0 = float2(h6.x, h7.x), xd1 = float2(h6.y, h7.y), xd2 = float2(h6.z, h7.z), xd3 = float2(h6.w, h7.w);
                uint4 q0 = nc_ld_u128_a2(w0 + b * 16u);
                uint4 q1 = nc_ld_u128_a2(w1 + b * 16u);
                a0 += (nc_e2m1_dot8_bitf(q0.x, xa0, xa1, xa2, xa3)
                     + nc_e2m1_dot8_bitf(q0.y, xb0, xb1, xb2, xb3)
                     + nc_e2m1_dot8_bitf(q0.z, xc0, xc1, xc2, xc3)
                     + nc_e2m1_dot8_bitf(q0.w, xd0, xd1, xd2, xd3)) * e8m0_to_f32_p14(sc0[b]);
                a1 += (nc_e2m1_dot8_bitf(q1.x, xa0, xa1, xa2, xa3)
                     + nc_e2m1_dot8_bitf(q1.y, xb0, xb1, xb2, xb3)
                     + nc_e2m1_dot8_bitf(q1.z, xc0, xc1, xc2, xc3)
                     + nc_e2m1_dot8_bitf(q1.w, xd0, xd1, xd2, xd3)) * e8m0_to_f32_p14(sc1[b]);
            }
            a0 = simd_sum(a0) * tw;
            a1 = simd_sum(a1) * tw;
            if (lane == 0) {
                ulong dst = ulong(p0) * 768u + rr;
                pair_out[dst + 0u] = a0;
                pair_out[dst + 1u] = a1;
            }
        }
        return;
    }

    ushort fr = nc_mma_fm(lane), fc = nc_mma_fn(lane);
    uint cc = fc >> 1u, cc_x = fr >> 1u, p_x = fr & 1u;
    uint row0 = r_tg + fr, row1 = row0 + 8u;
    device const uchar *wb0 = wb + ulong(row0) * 2048u;
    device const uchar *wb1 = wb + ulong(row1) * 2048u;
    device const uchar *sb0 = sb + ulong(row0) * 128u;
    device const uchar *sb1 = sb + ulong(row1) * 128u;
    uint p_a = (fc < cnt) ? g.p[fc] : 0u;
    uint p_b = (fc + 1u < cnt) ? g.p[fc + 1u] : 0u;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint ch = sg; ch < 64u; ch += 4u) {
        uint ko = ch * 64u + cc_x * 16u + p_x * 4u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
        if (fc < cnt) {
            device const half *xp = moe_hid + ulong(p_a) * 4096u + ko;
            a0 = *(device const half4 *)xp;
            a1 = *(device const half4 *)(xp + 8u);
        }
        if (fc + 1u < cnt) {
            device const half *xp = moe_hid + ulong(p_b) * 4096u + ko;
            b0 = *(device const half4 *)xp;
            b1 = *(device const half4 *)(xp + 8u);
        }
        simdgroup_half8x8 Xm[8];
        Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
        Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
        Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
        Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
        Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
        Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
        Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
        Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
        uint wbo = ch * 32u + cc * 8u, soff = ch * 2u + (cc >> 1u);
        nc_mxfp4_nosmem_mma8_h(nc_ld_u64_a2(wb0 + wbo), e8m0_to_h16_p14(sb0[soff]), Xm, mc0);
        nc_mxfp4_nosmem_mma8_h(nc_ld_u64_a2(wb1 + wbo), e8m0_to_h16_p14(sb1[soff]), Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0 * 4 + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0 * 4 + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1 * 4 + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1 * 4 + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        uint row = (sg == 0u) ? row0 : row1;
        uint base = sg * 256u + lane * 2u;
        float s0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float s1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        if (fc < cnt) pair_out[ulong(p_a) * 768u + row] = s0 * topk_w[p_a];
        if (fc + 1u < cnt) pair_out[ulong(p_b) * 768u + row] = s1 * topk_w[p_b];
    }
}

kernel void nc_moe_reduce10_norm(
    constant uint *cfg [[buffer(0)]],
    device const float *pair_out [[buffer(1)]],
    device const ushort *norm_w [[buffer(2)]],
    device float *lat_norm [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint t = tgpig;
    device const float *base = pair_out + ulong(t) * 10 * D;
    device float *dst = lat_norm + ulong(t) * D;
    float sv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 3; ++j) {
        uint d = tid + j * 256;
        float s = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 10; ++k) s += base[k * D + d];
        sv[j] = s;
        ss += s * s;
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint j = 0; j < 3; ++j) {
        uint d = tid + j * 256;
        dst[d] = sv[j] * inv * bf16_to_f32(norm_w[d]);
    }
}

kernel void nc_moe_mxfp4_w1_grouped(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const uint *exp_offs [[buffer(2)]],
    device const uint *sorted_pairs [[buffer(3)]],
    device const float *lat_in [[buffer(4)]],
    device float *moe_hid [[buffer(5)]],
    device const uchar *s0 [[buffer(6)]],
    device const uchar *s1 [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgpig.x * 4 + sg;
    uint eid = tgpig.y;
    uint N = cfg[0];
    if (row >= N) return;
    uint p0 = exp_offs[eid];
    uint p1 = exp_offs[eid + 1];
    if (p0 >= p1) return;

    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w1_shard == 0 ? s0 : s1) + ed.w1_off;
    device const uchar *sb = (ed.w1s_shard == 0 ? s0 : s1) + ed.w1s_off;

    uint b_start = lane >> 1;
    uint half_b = (lane & 1u) * 8;
    for (uint base = p0; base < p1; base += 8) {
        uint cnt = min(8u, p1 - base);
        uint pairs[8];
        for (uint c = 0; c < cnt; ++c) pairs[c] = sorted_pairs[base + c];
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint b = b_start; b < 24; b += 16) {
            float sc = e8m0_to_f32(sb[ulong(row) * 24 + b]);
            device const ushort *wp = (device const ushort *)(wb + ulong(row) * 384 + b * 16 + half_b);
            uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
            uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
            float w0 = E2M1_LUT[b0.x & 15u] * sc, w1 = E2M1_LUT[b0.x >> 4] * sc;
            float w2 = E2M1_LUT[b0.y & 15u] * sc, w3 = E2M1_LUT[b0.y >> 4] * sc;
            float w4 = E2M1_LUT[b1.x & 15u] * sc, w5 = E2M1_LUT[b1.x >> 4] * sc;
            float w6 = E2M1_LUT[b1.y & 15u] * sc, w7 = E2M1_LUT[b1.y >> 4] * sc;
            float w8 = E2M1_LUT[b2.x & 15u] * sc, w9 = E2M1_LUT[b2.x >> 4] * sc;
            float w10 = E2M1_LUT[b2.y & 15u] * sc, w11 = E2M1_LUT[b2.y >> 4] * sc;
            float w12 = E2M1_LUT[b3.x & 15u] * sc, w13 = E2M1_LUT[b3.x >> 4] * sc;
            float w14 = E2M1_LUT[b3.y & 15u] * sc, w15 = E2M1_LUT[b3.y >> 4] * sc;
            for (uint c = 0; c < cnt; ++c) {
                uint tok = pairs[c] / 10;
                device const float *xb = lat_in + ulong(tok) * 768 + b * 32 + half_b * 2;
                float4 x0 = *(device const float4 *)(xb);
                float4 x1 = *(device const float4 *)(xb + 4);
                float4 x2 = *(device const float4 *)(xb + 8);
                float4 x3 = *(device const float4 *)(xb + 12);
                acc[c] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w
                        + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w
                        + w8 * x2.x + w9 * x2.y + w10 * x2.z + w11 * x2.w
                        + w12 * x3.x + w13 * x3.y + w14 * x3.z + w15 * x3.w;
            }
        }
        for (uint c = 0; c < cnt; ++c) {
            float v = simd_sum(acc[c]);
            if (lane == 0) {
                moe_hid[ulong(pairs[c]) * 4096 + row] = nc_clamped_relu2(v);
            }
        }
    }
}

kernel void nc_moe_mxfp4_w2_grouped(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const uint *exp_offs [[buffer(2)]],
    device const uint *sorted_pairs [[buffer(3)]],
    device const float *topk_w [[buffer(4)]],
    device const float *moe_hid [[buffer(5)]],
    device float *pair_out [[buffer(6)]],
    device const uchar *s0 [[buffer(7)]],
    device const uchar *s1 [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgpig.x * 4 + sg;
    uint eid = tgpig.y;
    uint N = cfg[0];
    if (row >= N) return;
    uint p0 = exp_offs[eid];
    uint p1 = exp_offs[eid + 1];
    if (p0 >= p1) return;

    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w2_shard == 0 ? s0 : s1) + ed.w2_off;
    device const uchar *sb = (ed.w2s_shard == 0 ? s0 : s1) + ed.w2s_off;

    uint b_start = lane >> 1;
    uint half_b = (lane & 1u) * 8;
    for (uint base = p0; base < p1; base += 8) {
        uint cnt = min(8u, p1 - base);
        uint pairs[8];
        for (uint c = 0; c < cnt; ++c) pairs[c] = sorted_pairs[base + c];
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint b = b_start; b < 128; b += 16) {
            float sc = e8m0_to_f32(sb[ulong(row) * 128 + b]);
            device const ushort *wp = (device const ushort *)(wb + ulong(row) * 2048 + b * 16 + half_b);
            uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
            uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
            float w0 = E2M1_LUT[b0.x & 15u] * sc, w1 = E2M1_LUT[b0.x >> 4] * sc;
            float w2 = E2M1_LUT[b0.y & 15u] * sc, w3 = E2M1_LUT[b0.y >> 4] * sc;
            float w4 = E2M1_LUT[b1.x & 15u] * sc, w5 = E2M1_LUT[b1.x >> 4] * sc;
            float w6 = E2M1_LUT[b1.y & 15u] * sc, w7 = E2M1_LUT[b1.y >> 4] * sc;
            float w8 = E2M1_LUT[b2.x & 15u] * sc, w9 = E2M1_LUT[b2.x >> 4] * sc;
            float w10 = E2M1_LUT[b2.y & 15u] * sc, w11 = E2M1_LUT[b2.y >> 4] * sc;
            float w12 = E2M1_LUT[b3.x & 15u] * sc, w13 = E2M1_LUT[b3.x >> 4] * sc;
            float w14 = E2M1_LUT[b3.y & 15u] * sc, w15 = E2M1_LUT[b3.y >> 4] * sc;
            for (uint c = 0; c < cnt; ++c) {
                device const float *xb = moe_hid + ulong(pairs[c]) * 4096 + b * 32 + half_b * 2;
                float4 x0 = *(device const float4 *)(xb);
                float4 x1 = *(device const float4 *)(xb + 4);
                float4 x2 = *(device const float4 *)(xb + 8);
                float4 x3 = *(device const float4 *)(xb + 12);
                acc[c] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w
                        + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w
                        + w8 * x2.x + w9 * x2.y + w10 * x2.z + w11 * x2.w
                        + w12 * x3.x + w13 * x3.y + w14 * x3.z + w15 * x3.w;
            }
        }
        for (uint c = 0; c < cnt; ++c) {
            float v = simd_sum(acc[c]);
            if (lane == 0) {
                pair_out[ulong(pairs[c]) * 768 + row] = v * topk_w[pairs[c]];
            }
        }
    }
}

kernel void nc_moe_reduce10(
    constant uint *cfg [[buffer(0)]],
    device const float *pair_out [[buffer(1)]],
    device float *lat_out [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint D = cfg[0], T = cfg[1];
    uint d = gid.x, t = gid.y;
    if (d >= D || t >= T) return;
    float s = 0.0f;
    for (uint k = 0; k < 10; ++k) s += pair_out[(ulong(t) * 10 + k) * D + d];
    lat_out[ulong(t) * D + d] = s;
}

struct nc_moe_tile {
    uint eid;
    uint p0;
    uint cnt;
    uint _pad;
};

kernel void nc_moe_sort_and_tiles(
    constant uint *cfg [[buffer(0)]],
    device const int *topk_ids [[buffer(1)]],
    device uint *exp_offs [[buffer(2)]],
    device uint *sorted_pairs [[buffer(3)]],
    device nc_moe_tile *tiles [[buffer(4)]],
    device uint *ind_w1 [[buffer(5)]],
    device uint *ind_w2 [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint n_pairs = cfg[0];
    uint bm = cfg[1];
    uint gx_w1 = cfg[2];
    uint gx_w2 = cfg[3];
    threadgroup atomic_uint counts[512];
    threadgroup uint offs[513];
    for (uint e = tid; e < 512; e += 256) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_pairs; i += 256) {
        uint e = uint(topk_ids[i]);
        if (e < 512) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint run = 0;
        uint n_tiles = 0;
        for (uint e = 0; e < 512; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offs[e] = run;
            exp_offs[e] = run;
            atomic_store_explicit(&counts[e], run, memory_order_relaxed);
            for (uint off = 0; off < c; off += bm) {
                uint tc = min(bm, c - off);
                tiles[n_tiles].eid = e;
                tiles[n_tiles].p0 = run + off;
                tiles[n_tiles].cnt = tc;
                tiles[n_tiles]._pad = 0;
                n_tiles++;
            }
            run += c;
        }
        offs[512] = run;
        exp_offs[512] = run;
        ind_w1[0] = gx_w1; ind_w1[1] = n_tiles; ind_w1[2] = 1;
        ind_w2[0] = gx_w2; ind_w2[1] = n_tiles; ind_w2[2] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_pairs; i += 256) {
        uint e = uint(topk_ids[i]);
        if (e < 512) {
            uint dst = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            sorted_pairs[dst] = i;
        }
    }
}

kernel void nc_moe_gather_lat(
    constant uint *cfg [[buffer(0)]],
    device const uint *sorted_pairs [[buffer(1)]],
    device const float *lat_in [[buffer(2)]],
    device half *lat_sorted [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n_pairs = cfg[0];
    uint d = gid.x;
    uint p = gid.y;
    if (d >= 768 || p >= n_pairs) return;
    uint tok = sorted_pairs[p] / 10;
    lat_sorted[ulong(p) * 768 + d] = half(lat_in[ulong(tok) * 768 + d]);
}

kernel void nc_moe_mxfp4_w1_tc(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const nc_moe_tile *tiles [[buffer(2)]],
    device const half *lat_sorted [[buffer(3)]],
    device half *moe_hid_sorted [[buffer(4)]],
    device const uchar *s0 [[buffer(5)]],
    device const uchar *s1 [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0];
    uint n0 = tgpig.x * 64;
    nc_moe_tile tl = tiles[tgpig.y];
    uint eid = tl.eid, p0 = tl.p0, cnt = tl.cnt;

    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w1_shard == 0 ? s0 : s1) + ed.w1_off;
    device const uchar *sb_ptr = (ed.w1s_shard == 0 ? s0 : s1) + ed.w1s_off;

    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    bool ok_x = (r_x < cnt);
    uint ib_b = q_x * 4 + (r_x >> 3);
    uint ly_x = r_x & 7u;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64 * 32;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sbp = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
    for (uint b = 0; b < 24; ++b) {
        half sc = e8m0_to_h16_p14(sb_ptr[ulong(row_g) * 24 + b]);
        uint2 w64 = nc_ld_u64_a2(wb + ulong(row_g) * 384 + b * 16 + hi_w * 8);
        half4 a0, a1, a2, a3;
        nc_e2m1_u32_to_h4x2(w64.x, sc, a0, a1);
        nc_e2m1_u32_to_h4x2(w64.y, sc, a2, a3);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (ok_x) {
            device const half4 *xp = (device const half4 *)(lat_sorted + ulong(p0 + r_x) * 768 + b * 32 + q_x * 8);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = a0; sa_base[1] = a1;
        sa_base[128] = a2; sa_base[129] = a3;
        sbp[0] = x0; sbp[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }

    threadgroup float *sc_out = smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            simdgroup_store(mc[j * 4 + i], sc_out + (sgr * 16 + j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < cnt * 64; idx += 128) {
        uint lm = idx >> 6, ln = idx & 63u;
        moe_hid_sorted[ulong(p0 + lm) * 4096 + n0 + ln] = half(nc_clamped_relu2(sc_out[idx]));
    }
}

kernel void nc_moe_mxfp4_w2_tc(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const nc_moe_tile *tiles [[buffer(2)]],
    device const uint *sorted_pairs [[buffer(3)]],
    device const float *topk_w [[buffer(4)]],
    device const half *moe_hid_sorted [[buffer(5)]],
    device float *pair_out [[buffer(6)]],
    device const uchar *s0 [[buffer(7)]],
    device const uchar *s1 [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0];
    uint n0 = tgpig.x * 64;
    nc_moe_tile tl = tiles[tgpig.y];
    uint eid = tl.eid, p0 = tl.p0, cnt = tl.cnt;

    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w2_shard == 0 ? s0 : s1) + ed.w2_off;
    device const uchar *sb_ptr = (ed.w2s_shard == 0 ? s0 : s1) + ed.w2s_off;

    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    bool ok_x = (r_x < cnt);
    uint ib_b = q_x * 4 + (r_x >> 3);
    uint ly_x = r_x & 7u;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64 * 32;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sbp = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
    for (uint b = 0; b < 128; ++b) {
        half sc = e8m0_to_h16_p14(sb_ptr[ulong(row_g) * 128 + b]);
        uint2 w64 = nc_ld_u64_a2(wb + ulong(row_g) * 2048 + b * 16 + hi_w * 8);
        half4 a0, a1, a2, a3;
        nc_e2m1_u32_to_h4x2(w64.x, sc, a0, a1);
        nc_e2m1_u32_to_h4x2(w64.y, sc, a2, a3);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (ok_x) {
            device const half4 *xp = (device const half4 *)(moe_hid_sorted + ulong(p0 + r_x) * 4096 + b * 32 + q_x * 8);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = a0; sa_base[1] = a1;
        sa_base[128] = a2; sa_base[129] = a3;
        sbp[0] = x0; sbp[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }

    threadgroup float *sc_out = smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            simdgroup_store(mc[j * 4 + i], sc_out + (sgr * 16 + j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < cnt * 64; idx += 128) {
        uint lm = idx >> 6, ln = idx & 63u;
        uint pair = sorted_pairs[p0 + lm];
        pair_out[ulong(pair) * 768 + n0 + ln] = sc_out[idx] * topk_w[pair];
    }
}

kernel void nc_moe_mxfp4_w1_tc16(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const nc_moe_tile *tiles [[buffer(2)]],
    device const half *lat_sorted [[buffer(3)]],
    device half *moe_hid_sorted [[buffer(4)]],
    device const uchar *s0 [[buffer(5)]],
    device const uchar *s1 [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0];
    uint n0 = tgpig.x * 128;
    nc_moe_tile tl = tiles[tgpig.y];
    uint eid = tl.eid, p0 = tl.p0, cnt = tl.cnt;

    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w1_shard == 0 ? s0 : s1) + ed.w1_off;
    device const uchar *sb_ptr = (ed.w1s_shard == 0 ? s0 : s1) + ed.w1s_off;

    uint row_g = min(n0 + tid, N - 1);
    uint in_w = tid >> 3, lr_w = tid & 7u;
    uint r_x = tid >> 3, q_x = tid & 7u;
    bool ok_x = (r_x < cnt);
    uint ib_b = (q_x >> 1) * 2 + (r_x >> 3);
    uint ly_x = r_x & 7u;
    uint k_sub = (q_x & 1u) * 4;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2304];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 128 * 32;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + in_w * 64u + lr_w * 8u);
    for (uint b = 0; b < 24; ++b) {
        half sc = e8m0_to_h16_p14(sb_ptr[ulong(row_g) * 24 + b]);
        uint4 w128 = nc_ld_u128_a2(wb + ulong(row_g) * 384 + b * 16);
        half4 a0, a1, a2, a3, a4, a5, a6, a7;
        nc_e2m1_u32_to_h4x2(w128.x, sc, a0, a1);
        nc_e2m1_u32_to_h4x2(w128.y, sc, a2, a3);
        nc_e2m1_u32_to_h4x2(w128.z, sc, a4, a5);
        nc_e2m1_u32_to_h4x2(w128.w, sc, a6, a7);
        half4 xv = half4(0.0h);
        if (ok_x) {
            xv = *(device const half4 *)(lat_sorted + ulong(p0 + r_x) * 768 + b * 32 + q_x * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = a0; sa_base[1] = a1;
        sa_base[256] = a2; sa_base[257] = a3;
        sa_base[512] = a4; sa_base[513] = a5;
        sa_base[768] = a6; sa_base[769] = a7;
        *(threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8 + k_sub) = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + simd * 4 * 64;
        threadgroup const half *lsmb = sb;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 16 * 64; lsmb += 2 * 64;
        }
    }

    threadgroup float *sc_out = smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            simdgroup_store(mc[j * 4 + i], sc_out + (j * 8) * 128 + simd * 32 + i * 8, 128, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < cnt * 128; idx += 128) {
        uint lm = idx >> 7, ln = idx & 127u;
        moe_hid_sorted[ulong(p0 + lm) * 4096 + n0 + ln] = half(nc_clamped_relu2(sc_out[idx]));
    }
}

kernel void nc_moe_mxfp4_w2_tc16(
    constant uint *cfg [[buffer(0)]],
    device const nc_expert_desc *descs [[buffer(1)]],
    device const nc_moe_tile *tiles [[buffer(2)]],
    device const uint *sorted_pairs [[buffer(3)]],
    device const float *topk_w [[buffer(4)]],
    device const half *moe_hid_sorted [[buffer(5)]],
    device float *pair_out [[buffer(6)]],
    device const uchar *s0 [[buffer(7)]],
    device const uchar *s1 [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0];
    uint n0 = tgpig.x * 64;
    nc_moe_tile tl = tiles[tgpig.y];
    uint eid = tl.eid, p0 = tl.p0, cnt = tl.cnt;

    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w2_shard == 0 ? s0 : s1) + ed.w2_off;
    device const uchar *sb_ptr = (ed.w2s_shard == 0 ? s0 : s1) + ed.w2s_off;

    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_x = tid >> 3, q_x = tid & 7u;
    bool ok_x = (r_x < cnt);
    uint ib_b = (q_x >> 1) * 2 + (r_x >> 3);
    uint ly_x = r_x & 7u;
    uint k_sub = (q_x & 1u) * 4;

    simdgroup_float8x8 mc[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1280];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64 * 32;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    for (uint b = 0; b < 128; ++b) {
        half sc = e8m0_to_h16_p14(sb_ptr[ulong(row_g) * 128 + b]);
        uint2 w64 = nc_ld_u64_a2(wb + ulong(row_g) * 2048 + b * 16 + hi_w * 8);
        half4 a0, a1, a2, a3;
        nc_e2m1_u32_to_h4x2(w64.x, sc, a0, a1);
        nc_e2m1_u32_to_h4x2(w64.y, sc, a2, a3);
        half4 xv = half4(0.0h);
        if (ok_x) {
            xv = *(device const half4 *)(moe_hid_sorted + ulong(p0 + r_x) * 4096 + b * 32 + q_x * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = a0; sa_base[1] = a1;
        sa_base[128] = a2; sa_base[129] = a3;
        *(threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8 + k_sub) = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + simd * 2 * 64;
        threadgroup const half *lsmb = sb;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[2], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                #pragma unroll
                for (uint i = 0; i < 2; ++i) simdgroup_multiply_accumulate(mc[j * 2 + i], mb[j], ma[i], mc[j * 2 + i]);
            }
            lsma += 8 * 64; lsmb += 2 * 64;
        }
    }

    threadgroup float *sc_out = smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            simdgroup_store(mc[j * 2 + i], sc_out + (j * 8) * 64 + simd * 16 + i * 8, 64, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < cnt * 64; idx += 128) {
        uint lm = idx >> 6, ln = idx & 63u;
        uint pair = sorted_pairs[p0 + lm];
        pair_out[ulong(pair) * 768 + n0 + ln] = sc_out[idx] * topk_w[pair];
    }
}

kernel void nc_argmax_stage1(
    constant uint *cfg [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    device float *part_v [[buffer(2)]],
    device int *part_i [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint V = cfg[0];
    uint blk = tgpig.x;
    uint tok = tgpig.y;
    device const float *lp = logits + ulong(tok) * V;
    uint base = blk * 1024;
    float bv = -1e30f;
    int bi = 0;
    uint idx4 = base + tid * 4;
    if (idx4 + 4 <= V) {
        float4 v = *(device const float4 *)(lp + idx4);
        if (v.x > bv) { bv = v.x; bi = int(idx4); }
        if (v.y > bv) { bv = v.y; bi = int(idx4 + 1); }
        if (v.z > bv) { bv = v.z; bi = int(idx4 + 2); }
        if (v.w > bv) { bv = v.w; bi = int(idx4 + 3); }
    } else {
        for (uint k = 0; k < 4; ++k) {
            uint idx = idx4 + k;
            if (idx < V) {
                float v = lp[idx];
                if (v > bv) { bv = v; bi = int(idx); }
            }
        }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    float smax = simd_max(bv);
    uint mask = (uint)((simd_vote::vote_t)simd_ballot(bv == smax));
    uint win = ctz(mask);
    int wi = simd_broadcast(bi, win);
    if (lane == 0) { sv[sg] = smax; si[sg] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fv = sv[0];
        int fi = si[0];
        for (uint k = 1; k < 8; ++k) {
            if (sv[k] > fv) { fv = sv[k]; fi = si[k]; }
        }
        part_v[ulong(tok) * 256 + blk] = fv;
        part_i[ulong(tok) * 256 + blk] = fi;
    }
}

kernel void nc_argmax_stage2(
    constant uint *cfg [[buffer(0)]],
    device const float *part_v [[buffer(1)]],
    device const int *part_i [[buffer(2)]],
    device int *out_id [[buffer(3)]],
    device float *out_max [[buffer(4)]],
    device uint *out_cnt [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint n = cfg[0];
    uint write_aux = cfg[1];
    uint tok = tgpig.y;
    device const float *pv = part_v + ulong(tok) * 256;
    device const int *pi = part_i + ulong(tok) * 256;
    float bv = tid < n ? pv[tid] : -1e30f;
    int bi = tid < n ? pi[tid] : 0;
    float smax = simd_max(bv);
    uint mask = (uint)((simd_vote::vote_t)simd_ballot(bv == smax));
    uint win = ctz(mask);
    int wi = simd_broadcast(bi, win);
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0) { sv[sg] = smax; si[sg] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fv = sv[0];
        int fi = si[0];
        for (uint k = 1; k < 8; ++k) {
            if (sv[k] > fv) { fv = sv[k]; fi = si[k]; }
        }
        out_id[tok] = fi;
        if (write_aux) {
            out_max[tok] = fv;
            out_cnt[tok] = 0u;
        }
    }
}

kernel void nc_sample_filter(
    constant uint *cfg [[buffer(0)]],
    constant float *fcfg [[buffer(1)]],
    device const float *logits [[buffer(2)]],
    device const float *max_vals [[buffer(3)]],
    device atomic_uint *counts [[buffer(4)]],
    device float *cand_v [[buffer(5)]],
    device int *cand_i [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint V = cfg[0];
    uint cap = cfg[1];
    uint blk = tgpig.x;
    uint tok = tgpig.y;
    float thresh = max_vals[tok] - fcfg[0];
    device const float *lp = logits + ulong(tok) * V;
    uint idx4 = blk * 1024 + tid * 4;
    if (idx4 + 4 <= V) {
        float4 v = *(device const float4 *)(lp + idx4);
        if (v.x >= thresh || v.y >= thresh || v.z >= thresh || v.w >= thresh) {
            float arr[4] = { v.x, v.y, v.z, v.w };
            for (uint k = 0; k < 4; ++k) {
                if (arr[k] >= thresh) {
                    uint pos = atomic_fetch_add_explicit(&counts[tok], 1u, memory_order_relaxed);
                    if (pos < cap) {
                        cand_v[ulong(tok) * cap + pos] = arr[k];
                        cand_i[ulong(tok) * cap + pos] = int(idx4 + k);
                    }
                }
            }
        }
    } else {
        for (uint k = 0; k < 4; ++k) {
            uint idx = idx4 + k;
            if (idx < V) {
                float val = lp[idx];
                if (val >= thresh) {
                    uint pos = atomic_fetch_add_explicit(&counts[tok], 1u, memory_order_relaxed);
                    if (pos < cap) {
                        cand_v[ulong(tok) * cap + pos] = val;
                        cand_i[ulong(tok) * cap + pos] = int(idx);
                    }
                }
            }
        }
    }
}

kernel void nc_mtp_prep_ids(
    constant uint *cfg [[buffer(0)]],
    device const int *tok_ids [[buffer(1)]],
    device const ushort *emb_w [[buffer(2)]],
    device const float *h_in [[buffer(3)]],
    device const ushort *norm_e_w [[buffer(4)]],
    device const ushort *norm_h_w [[buffer(5)]],
    device float *cat_out [[buffer(6)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint D4 = D >> 2;
    uint t = tgpig;
    int id = tok_ids[t];
    device const ushort *ep = emb_w + ulong(id) * D;
    device const float4 *hp = (device const float4 *)(h_in + ulong(t) * D);
    device float4 *dst = (device float4 *)(cat_out + ulong(t) * (2 * D));
    device const ushort4 *nwe = (device const ushort4 *)norm_e_w;
    device const ushort4 *nwh = (device const ushort4 *)norm_h_w;

    float4 ev[3], hv[3];
    float sse = 0.0f, ssh = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        uint b = idx * 4;
        float4 e = float4(bf16_to_f32(ep[b]), bf16_to_f32(ep[b + 1]),
                          bf16_to_f32(ep[b + 2]), bf16_to_f32(ep[b + 3]));
        float4 h = hp[idx];
        ev[k] = e;
        hv[k] = h;
        sse += dot(e, e);
        ssh += dot(h, h);
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    threadgroup float sme[8], smh[8];
    if (lane == 0) { sme[sg] = sse; smh[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float ve = simd_sum(lane < 8 ? sme[lane] : 0.0f);
        float vh = simd_sum(lane < 8 ? smh[lane] : 0.0f);
        if (lane == 0) {
            sme[0] = rsqrt(ve / float(D) + 1e-5f);
            smh[0] = rsqrt(vh / float(D) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inve = sme[0], invh = smh[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 we = nwe[idx];
        ushort4 wh = nwh[idx];
        float4 wfe = float4(bf16_to_f32(we.x), bf16_to_f32(we.y), bf16_to_f32(we.z), bf16_to_f32(we.w));
        float4 wfh = float4(bf16_to_f32(wh.x), bf16_to_f32(wh.y), bf16_to_f32(wh.z), bf16_to_f32(wh.w));
        dst[idx] = ev[k] * inve * wfe;
        dst[D4 + idx] = hv[k] * invh * wfh;
    }
}

kernel void nc_mtp_prep_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *emb [[buffer(1)]],
    device const float *h_in [[buffer(2)]],
    device const ushort *norm_e_w [[buffer(3)]],
    device const ushort *norm_h_w [[buffer(4)]],
    device float *cat_out [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint D4 = D >> 2;
    uint t = tgpig;
    device const float4 *ep = (device const float4 *)(emb + ulong(t) * D);
    device const float4 *hp = (device const float4 *)(h_in + ulong(t) * D);
    device float4 *dst = (device float4 *)(cat_out + ulong(t) * (2 * D));
    device const ushort4 *nwe = (device const ushort4 *)norm_e_w;
    device const ushort4 *nwh = (device const ushort4 *)norm_h_w;
    float4 ev[3], hv[3];
    float sse = 0.0f, ssh = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 e = ep[idx];
        float4 h = hp[idx];
        ev[k] = e;
        hv[k] = h;
        sse += dot(e, e);
        ssh += dot(h, h);
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    threadgroup float sme[8], smh[8];
    if (lane == 0) { sme[sg] = sse; smh[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float ve = simd_sum(lane < 8 ? sme[lane] : 0.0f);
        float vh = simd_sum(lane < 8 ? smh[lane] : 0.0f);
        if (lane == 0) {
            sme[0] = rsqrt(ve / float(D) + 1e-5f);
            smh[0] = rsqrt(vh / float(D) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inve = sme[0], invh = smh[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 we = nwe[idx];
        ushort4 wh = nwh[idx];
        float4 wfe = float4(bf16_to_f32(we.x), bf16_to_f32(we.y), bf16_to_f32(we.z), bf16_to_f32(we.w));
        float4 wfh = float4(bf16_to_f32(wh.x), bf16_to_f32(wh.y), bf16_to_f32(wh.z), bf16_to_f32(wh.w));
        dst[idx] = ev[k] * inve * wfe;
        dst[D4 + idx] = hv[k] * invh * wfh;
    }
}

kernel void nc_add_rms_norm(
    constant uint *cfg [[buffer(0)]],
    device float *res [[buffer(1)]],
    device const float *upd [[buffer(2)]],
    device const ushort *norm_w [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint t = tgpig;
    device float4 *rp = (device float4 *)(res + ulong(t) * D);
    device const float4 *up = (device const float4 *)(upd + ulong(t) * D);
    device float4 *dst = (device float4 *)(out + ulong(t) * D);
    device const ushort4 *nw = (device const ushort4 *)norm_w;
    float4 vv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 v = rp[idx] + up[idx];
        rp[idx] = v;
        vv[k] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 w = nw[idx];
        float4 wf = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        dst[idx] = vv[k] * inv * wf;
    }
}

kernel void nc_add2_rms_norm(
    constant uint *cfg [[buffer(0)]],
    device const float *res [[buffer(1)]],
    device const float *a [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device const ushort *norm_w [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    uint t = tgpig;
    device const float4 *rp = (device const float4 *)(res + ulong(t) * D);
    device const float4 *ap = (device const float4 *)(a + ulong(t) * D);
    device const float4 *bp = (device const float4 *)(b + ulong(t) * D);
    device float4 *dst = (device float4 *)(out + ulong(t) * D);
    device const ushort4 *nw = (device const ushort4 *)norm_w;
    float4 vv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        float4 v = rp[idx] + ap[idx] + bp[idx];
        vv[k] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = simd_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = rsqrt(v / float(D) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        uint idx = tid + k * 256;
        ushort4 w = nw[idx];
        float4 wf = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        dst[idx] = vv[k] * inv * wf;
    }
}

kernel void nc_copy_buf_v4(
    constant uint *cfg [[buffer(0)]],
    device const float4 *src [[buffer(1)]],
    device float4 *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < cfg[0]) dst[gid] = src[gid];
}

kernel void nc_copy_i32_1(
    device const int *src [[buffer(0)]],
    device int *dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0) dst[0] = src[0];
}

kernel void nc_write_sentinel(
    constant uint *cfg [[buffer(0)]],
    device atomic_uint *sentinel [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&sentinel[cfg[0]], cfg[1], memory_order_relaxed);
    }
}

kernel void nc_mtp_prep(
    constant uint *cfg [[buffer(0)]],
    device const int *tok_id [[buffer(1)]],
    device const ushort *emb_w [[buffer(2)]],
    device const float *h_prev [[buffer(3)]],
    device const ushort *norm_e_w [[buffer(4)]],
    device const ushort *norm_h_w [[buffer(5)]],
    device float *cat_out [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint D = cfg[0];
    int tok = tok_id[0];
    device const ushort *ep = emb_w + ulong(tok) * D;
    float sse = 0.0f, ssh = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float ev = bf16_to_f32(ep[i]);
        float hv = h_prev[i];
        cat_out[i] = ev;
        cat_out[D + i] = hv;
        sse += ev * ev;
        ssh += hv * hv;
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    threadgroup float sme[8], smh[8];
    if (lane == 0) { sme[sg] = sse; smh[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float ve = simd_sum(lane < 8 ? sme[lane] : 0.0f);
        float vh = simd_sum(lane < 8 ? smh[lane] : 0.0f);
        if (lane == 0) {
            sme[0] = rsqrt(ve / float(D) + 1e-5f);
            smh[0] = rsqrt(vh / float(D) + 1e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inve = sme[0], invh = smh[0];
    for (uint i = tid; i < D; i += 256) {
        cat_out[i] = cat_out[i] * inve * bf16_to_f32(norm_e_w[i]);
        cat_out[D + i] = cat_out[D + i] * invh * bf16_to_f32(norm_h_w[i]);
    }
}

kernel void nc_add_vec(
    constant uint *cfg [[buffer(0)]],
    device float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < cfg[0]) A[gid] += B[gid];
}

kernel void nc_copy_buf(
    constant uint *cfg [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < cfg[0]) dst[gid] = src[gid];
}

kernel void nc_topk_stage1(
    constant uint *cfg [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    device float *part_v [[buffer(2)]],
    device int *part_i [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint V = cfg[0];
    uint k_keep = cfg[1];
    uint blk = tgpig.x;
    uint tok = tgpig.y;
    device const float *lp = logits + ulong(tok) * V;

    float vals[4];
    float orig_v[4];
    int ids[4];
    uint n_r = (V + 65535u) >> 16u;
    if (n_r > 4u) n_r = 4u;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        uint idx = (r * 256u + blk) * 256u + tid;
        float v = (r < n_r && idx < V) ? lp[idx] : -1e30f;
        vals[r] = v;
        orig_v[r] = v;
        ids[r] = int(idx);
    }

    threadgroup float sv[8];
    threadgroup int si[8];
    threadgroup int win_id;
    threadgroup float blk_max;

    ulong out_base = (ulong(tok) * 256u + blk) * k_keep;
    for (uint k = 0u; k < k_keep; ++k) {
        float bv = vals[0];
        int bi = ids[0];
        if (n_r > 1u && vals[1] > bv) { bv = vals[1]; bi = ids[1]; }
        if (n_r > 2u && vals[2] > bv) { bv = vals[2]; bi = ids[2]; }
        if (n_r > 3u && vals[3] > bv) { bv = vals[3]; bi = ids[3]; }

        float smax = simd_max(bv);
        uint mask = (uint)((simd_vote::vote_t)simd_ballot(bv == smax));
        uint wl = ctz(mask);
        int wi = simd_broadcast(bi, wl);
        if (lane == 0) { sv[sg] = smax; si[sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float fv = sv[0];
            int fi = si[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) {
                    fv = sv[s]; fi = si[s];
                }
            }
            win_id = fi;
            if (k == 0u) blk_max = fv;
            part_v[out_base + k] = fv;
            part_i[out_base + k] = fi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int w = win_id;
        if (ids[0] == w) vals[0] = -1e30f;
        else if (n_r > 1u && ids[1] == w) vals[1] = -1e30f;
        else if (n_r > 2u && ids[2] == w) vals[2] = -1e30f;
        else if (n_r > 3u && ids[3] == w) vals[3] = -1e30f;
    }

    float bm = blk_max;
    float ls = 0.0f;
    if (bm > -1e20f) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < n_r && orig_v[r] > -1e20f) {
                ls += exp(orig_v[r] - bm);
            }
        }
    }
    ls = simd_sum(ls);
    if (lane == 0) sv[sg] = ls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sv[0] + sv[1] + sv[2] + sv[3] + sv[4] + sv[5] + sv[6] + sv[7];
        part_ml[ulong(tok) * 256u + blk] = float2(bm, tot);
    }
}

kernel void nc_topk_stage2(
    constant uint *cfg [[buffer(0)]],
    device const float *part_v [[buffer(1)]],
    device const int *part_i [[buffer(2)]],
    device float *topk_v [[buffer(3)]],
    device int *topk_i [[buffer(4)]],
    device int *argmax_out [[buffer(5)]],
    device const float2 *part_ml [[buffer(6)]],
    device float *topk_z [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint k_stage1 = cfg[0];
    uint k_out = cfg[1];
    uint tok = tgpig.y;
    uint n_in = 256u * k_stage1;
    device const float *pv = part_v + ulong(tok) * n_in;
    device const int *pi = part_i + ulong(tok) * n_in;

    float vals[8];
    int ids[8];
    for (uint r = 0u; r < 8u; ++r) {
        if (r < k_stage1) {
            uint idx = r * 256u + tid;
            vals[r] = pv[idx];
            ids[r] = pi[idx];
        } else {
            vals[r] = -1e30f;
            ids[r] = -1;
        }
    }

    threadgroup float sv[8];
    threadgroup int si[8];
    threadgroup int win_id;
    threadgroup float gmax;

    ulong out_base = ulong(tok) * k_out;
    for (uint k = 0u; k < k_out; ++k) {
        float bv = vals[0];
        int bi = ids[0];
        for (uint r = 1u; r < k_stage1; ++r) {
            if (vals[r] > bv) { bv = vals[r]; bi = ids[r]; }
        }
        float smax = simd_max(bv);
        uint mask = (uint)((simd_vote::vote_t)simd_ballot(bv == smax));
        uint wl = ctz(mask);
        int wi = simd_broadcast(bi, wl);
        if (lane == 0) { sv[sg] = smax; si[sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float fv = sv[0];
            int fi = si[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) {
                    fv = sv[s]; fi = si[s];
                }
            }
            win_id = fi;
            topk_v[out_base + k] = fv;
            topk_i[out_base + k] = fi;
            if (k == 0u) {
                argmax_out[tok] = fi;
                gmax = fv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int w = win_id;
        for (uint r = 0u; r < k_stage1; ++r) {
            if (ids[r] == w) vals[r] = -1e30f;
        }
    }

    float gm = gmax;
    float2 ml = part_ml[ulong(tok) * 256u + tid];
    float c_sum = (ml.y > 0.0f && ml.x > -1e20f) ? (ml.y * exp(ml.x - gm)) : 0.0f;
    c_sum = simd_sum(c_sum);
    if (lane == 0) sv[sg] = c_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        topk_z[tok] = sv[0] + sv[1] + sv[2] + sv[3] + sv[4] + sv[5] + sv[6] + sv[7];
    }
}

kernel void nc_gdp_conv_silu_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    device const ushort *qw [[buffer(3)]],
    device const ushort *kw [[buffer(4)]],
    device const ushort *vw [[buffer(5)]],
    device float *qkv_out [[buffer(6)]],
    constant uint *slot_ids [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint B = cfg[0], stride = cfg[1];
    uint total_c = 16896;
    uint cid = gid.x;
    uint b = gid.y;
    if (cid >= total_c || b >= B) return;
    float w0, w1, w2, w3;
    if (cid < 3072) {
        device const ushort *wp = qw + cid * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else if (cid < 12288) {
        device const ushort *wp = kw + (cid - 3072) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else {
        device const ushort *wp = vw + (cid - 12288) * 4;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    }
    uint slot = slot_ids[b];
    device float *st = conv_state + (ulong(slot) * total_c + cid) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x = qkv_in[ulong(b) * stride + cid];
    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    qkv_out[ulong(b) * total_c + cid] = nc_silu(y);
    st[0] = s1; st[1] = s2; st[2] = x;
}

kernel void nc_gdp_recurrence_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const float *db [[buffer(2)]],
    device const ushort *A_log_w [[buffer(3)]],
    device const ushort *dt_bias_w [[buffer(4)]],
    device float *S_buf [[buffer(5)]],
    device float *O_buf [[buffer(6)]],
    constant uint *slot_ids [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint B = cfg[0];
    uint v_row = tgpig.x * 4 + sg;
    uint h = tgpig.y;
    uint b = tgpig.z;
    if (v_row >= 64 || h >= 24 || b >= B) return;

    uint slot = slot_ids[b];
    float a_exp = exp(bf16_to_f32(A_log_w[h]));
    float dt_b = bf16_to_f32(dt_bias_w[h]);
    device float *Sp = S_buf + ((ulong(slot) * 24 + ulong(h)) * 64 + v_row) * 128 + lane * 4;
    float4 s = *(device const float4 *)Sp;

    device const float *qkv_t = qkv + ulong(b) * 16896;
    device const float *db_t = db + ulong(b) * 96;
    float g = -a_exp * nc_softplus(db_t[h] + dt_b);
    s *= exp(g);

    for (uint r = 0; r < 3; ++r) {
        device const float *kp = qkv_t + 3072 + (h * 3 + r) * 128 + lane * 4;
        float4 kv = *(device const float4 *)kp;
        float kn2 = simd_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        kv *= rsqrt(kn2 + 1e-6f);
        float v_pred = simd_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
        float v_val = qkv_t[12288 + (h * 3 + r) * 64 + v_row];
        float beta = nc_sigmoid(db_t[24 + h * 3 + r]);
        float delta = (v_val - v_pred) * beta;
        s += delta * kv;
    }

    device const float *qp = qkv_t + h * 128 + lane * 4;
    float4 qv = *(device const float4 *)qp;
    float qn2 = simd_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    qv *= rsqrt(qn2 + 1e-6f) * 0.08838834764831845f;
    float o = simd_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
    if (lane == 0) {
        O_buf[ulong(b) * 1536 + h * 64 + v_row] = o;
    }
    *(device float4 *)Sp = s;
}

kernel void nc_mqa_kv_write_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device half *k_cache [[buffer(2)]],
    device half *v_cache [[buffer(3)]],
    constant uint *slot_ids [[buffer(4)]],
    constant uint *positions [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint B = cfg[0], max_ctx = cfg[1];
    uint d = gid.x;
    uint b = gid.y;
    if (d >= 256 || b >= B) return;
    uint slot = slot_ids[b];
    uint pos = positions[b];
    ulong src = ulong(b) * 4608;
    ulong dst = (ulong(slot) * max_ctx + pos) * 256 + d;
    k_cache[dst] = half(qkv[src + 4096 + d]);
    v_cache[dst] = half(qkv[src + 4352 + d]);
}

kernel void nc_mqa_attn_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint *slot_ids [[buffer(5)]],
    constant uint *positions [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint max_ctx = cfg[0];
    uint h = tgpig.x;
    uint b = tgpig.y;
    uint slot = slot_ids[b];
    uint seq_len = positions[b] + 1;
    device const float *qp = qkv + ulong(b) * 4608 + h * 256;
    device const half *kc = k_cache + ulong(slot) * max_ctx * 256;
    device const half *vc = v_cache + ulong(slot) * max_ctx * 256;

    float q0 = qp[lane * 8 + 0], q1 = qp[lane * 8 + 1], q2 = qp[lane * 8 + 2], q3 = qp[lane * 8 + 3];
    float q4 = qp[lane * 8 + 4], q5 = qp[lane * 8 + 5], q6 = qp[lane * 8 + 6], q7 = qp[lane * 8 + 7];
    const float sc = 0.0625f;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint s = sg; s < seq_len; s += 4) {
        device const half *kp = kc + ulong(s) * 256 + lane * 8;
        float dot = q0 * float(kp[0]) + q1 * float(kp[1]) + q2 * float(kp[2]) + q3 * float(kp[3])
                  + q4 * float(kp[4]) + q5 * float(kp[5]) + q6 * float(kp[6]) + q7 * float(kp[7]);
        float score = simd_sum(dot) * sc;
        float mn = max(m, score);
        float alpha = exp(m - mn);
        float p = exp(score - mn);
        l = l * alpha + p;
        device const half *vp = vc + ulong(s) * 256 + lane * 8;
        o0 = o0 * alpha + p * float(vp[0]);
        o1 = o1 * alpha + p * float(vp[1]);
        o2 = o2 * alpha + p * float(vp[2]);
        o3 = o3 * alpha + p * float(vp[3]);
        o4 = o4 * alpha + p * float(vp[4]);
        o5 = o5 * alpha + p * float(vp[5]);
        o6 = o6 * alpha + p * float(vp[6]);
        o7 = o7 * alpha + p * float(vp[7]);
        m = mn;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 256];
    if (lane == 0) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg * 256 + lane * 8 + 0] = o0; sm_o[sg * 256 + lane * 8 + 1] = o1;
    sm_o[sg * 256 + lane * 8 + 2] = o2; sm_o[sg * 256 + lane * 8 + 3] = o3;
    sm_o[sg * 256 + lane * 8 + 4] = o4; sm_o[sg * 256 + lane * 8 + 5] = o5;
    sm_o[sg * 256 + lane * 8 + 6] = o6; sm_o[sg * 256 + lane * 8 + 7] = o7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128) {
        float mg = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = exp(sm_m[0] - mg), w1 = exp(sm_m[1] - mg);
        float w2 = exp(sm_m[2] - mg), w3 = exp(sm_m[3] - mg);
        float inv_l = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
        device float *dst = out + ulong(b) * 4096 + h * 256;
        for (uint d = tid; d < 256; d += 128) {
            float val = sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1
                      + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3;
            dst[d] = val * inv_l;
        }
    }
}

kernel void nc_gdp_conv_rec_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_gate [[buffer(1)]],
    device const float *db [[buffer(2)]],
    device float *conv_state [[buffer(3)]],
    device const ushort *qw [[buffer(4)]],
    device const ushort *kw [[buffer(5)]],
    device const ushort *vw [[buffer(6)]],
    device const ushort *A_log_w [[buffer(7)]],
    device const ushort *dt_bias_w [[buffer(8)]],
    device float *S_buf [[buffer(9)]],
    device float *O_buf [[buffer(10)]],
    constant uint *slot_ids [[buffer(11)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint B = cfg[0], stride = cfg[1];
    uint vt = tgpig.x, h = tgpig.y, b = tgpig.z;
    if (vt >= 4u || h >= 24u || b >= B) return;

    uint slot = slot_ids[b];
    uint v_base = vt * 16u;
    const uint total_c = 16896u;
    device const float *qg = qkv_gate + ulong(b) * stride;
    device float *cs_base = conv_state + ulong(slot) * total_c * 3u;

    threadgroup float sm_q[128];
    threadgroup float sm_k[3][128];
    threadgroup float sm_v[3][16];

    if (sg <= 3u) {
        uint c_base;
        device const ushort *wp;
        if (sg == 0u) {
            c_base = h * 128u + lane * 4u;
            wp = qw + c_base * 4u;
        } else {
            uint kch = (h * 3u + (sg - 1u)) * 128u + lane * 4u;
            c_base = 3072u + kch;
            wp = kw + kch * 4u;
        }
        float4 w0 = float4(bf16_to_f32(wp[0]), bf16_to_f32(wp[4]), bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
        float4 w1 = float4(bf16_to_f32(wp[1]), bf16_to_f32(wp[5]), bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
        float4 w2 = float4(bf16_to_f32(wp[2]), bf16_to_f32(wp[6]), bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
        float4 w3 = float4(bf16_to_f32(wp[3]), bf16_to_f32(wp[7]), bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
        device float *st = cs_base + c_base * 3u;
        float4 s0 = float4(st[0], st[3], st[6], st[9]);
        float4 s1 = float4(st[1], st[4], st[7], st[10]);
        float4 s2 = float4(st[2], st[5], st[8], st[11]);
        float4 x = *(device const float4 *)(qg + c_base);
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        float4 a = float4(nc_silu(y.x), nc_silu(y.y), nc_silu(y.z), nc_silu(y.w));
        if (vt == 0u) {
            st[0] = s1.x; st[1] = s2.x; st[2] = x.x;
            st[3] = s1.y; st[4] = s2.y; st[5] = x.y;
            st[6] = s1.z; st[7] = s2.z; st[8] = x.z;
            st[9] = s1.w; st[10] = s2.w; st[11] = x.w;
        }
        float n2 = simd_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w);
        if (sg == 0u) {
            a *= rsqrt(n2 + 1e-6f) * 0.08838834764831845f;
            *(threadgroup float4 *)(sm_q + lane * 4u) = a;
        } else {
            a *= rsqrt(n2 + 1e-6f);
            *(threadgroup float4 *)(sm_k[sg - 1u] + lane * 4u) = a;
        }
    } else if (sg <= 6u && lane < 16u) {
        uint vch = (h * 3u + (sg - 4u)) * 64u + v_base + lane;
        uint c_base = 12288u + vch;
        device const ushort *wp = vw + vch * 4u;
        float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]);
        float w2 = bf16_to_f32(wp[2]), w3 = bf16_to_f32(wp[3]);
        device float *st = cs_base + c_base * 3u;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        float x = qg[c_base];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        sm_v[sg - 4u][lane] = nc_silu(y);
        st[0] = s1; st[1] = s2; st[2] = x;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v_row0 = v_base + sg * 2u;
    ulong s_off0 = ((ulong(slot) * 24u + ulong(h)) * 64u + v_row0) * 128u + lane * 4u;
    ulong s_off1 = s_off0 + 128u;
    float4 s0 = *(device const float4 *)(S_buf + s_off0);
    float4 s1 = *(device const float4 *)(S_buf + s_off1);

    device const float *db_t = db + ulong(b) * 96u;
    float a_exp = exp(bf16_to_f32(A_log_w[h]));
    float dt_b = bf16_to_f32(dt_bias_w[h]);
    float g_exp = exp(-a_exp * nc_softplus(db_t[h] + dt_b));
    s0 *= g_exp;
    s1 *= g_exp;

    #pragma unroll
    for (uint r = 0; r < 3u; ++r) {
        float4 kv = *(threadgroup const float4 *)(sm_k[r] + lane * 4u);
        float beta = nc_sigmoid(db_t[24u + h * 3u + r]);
        float v0 = sm_v[r][sg * 2u];
        float v1 = sm_v[r][sg * 2u + 1u];
        float p0 = simd_sum(dot(s0, kv));
        float p1 = simd_sum(dot(s1, kv));
        s0 = fma((v0 - p0) * beta, kv, s0);
        s1 = fma((v1 - p1) * beta, kv, s1);
    }

    float4 qv = *(threadgroup const float4 *)(sm_q + lane * 4u);
    float o0 = simd_sum(dot(s0, qv));
    float o1 = simd_sum(dot(s1, qv));
    if (lane == 0u) {
        O_buf[ulong(b) * 1536u + h * 64u + v_row0] = o0;
        O_buf[ulong(b) * 1536u + h * 64u + v_row0 + 1u] = o1;
    }
    *(device float4 *)(S_buf + s_off0) = s0;
    *(device float4 *)(S_buf + s_off1) = s1;
}

kernel void nc_gdp_conv_silu_pf_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    device const ushort *qw [[buffer(3)]],
    device const ushort *kw [[buffer(4)]],
    device const ushort *vw [[buffer(5)]],
    device float *qkv_out [[buffer(6)]],
    constant uint *slot_ids [[buffer(7)]],
    constant uint *offs [[buffer(8)]],
    constant uint *lens [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint B = cfg[0], stride = cfg[1];
    uint total_c = 16896u;
    uint cid = gid.x;
    uint b = gid.y;
    if (cid >= total_c || b >= B) return;
    float w0, w1, w2, w3;
    if (cid < 3072u) {
        device const ushort *wp = qw + cid * 4u;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else if (cid < 12288u) {
        device const ushort *wp = kw + (cid - 3072u) * 4u;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    } else {
        device const ushort *wp = vw + (cid - 12288u) * 4u;
        w0 = bf16_to_f32(wp[0]); w1 = bf16_to_f32(wp[1]);
        w2 = bf16_to_f32(wp[2]); w3 = bf16_to_f32(wp[3]);
    }
    uint slot = slot_ids[b];
    uint off = offs[b];
    uint len = lens[b];
    device float *st = conv_state + (ulong(slot) * total_c + cid) * 3u;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (uint i = 0; i < len; ++i) {
        uint t = off + i;
        float x = qkv_in[ulong(t) * stride + cid];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[ulong(t) * total_c + cid] = nc_silu(y);
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

kernel void nc_gdp_recurrence_pf_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const float *db [[buffer(2)]],
    device const ushort *A_log_w [[buffer(3)]],
    device const ushort *dt_bias_w [[buffer(4)]],
    device float *S_buf [[buffer(5)]],
    device float *O_buf [[buffer(6)]],
    constant uint *slot_ids [[buffer(7)]],
    constant uint *offs [[buffer(8)]],
    constant uint *lens [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint B = cfg[0];
    uint v_row = tgpig.x * 4u + sg;
    uint h = tgpig.y;
    uint b = tgpig.z;
    if (v_row >= 64u || h >= 24u || b >= B) return;

    uint slot = slot_ids[b];
    uint off = offs[b];
    uint len = lens[b];
    float a_exp = exp(bf16_to_f32(A_log_w[h]));
    float dt_b = bf16_to_f32(dt_bias_w[h]);
    device float *Sp = S_buf + ((ulong(slot) * 24u + ulong(h)) * 64u + v_row) * 128u + lane * 4u;
    float4 s = *(device const float4 *)Sp;

    for (uint i = 0; i < len; ++i) {
        uint t = off + i;
        device const float *qkv_t = qkv + ulong(t) * 16896u;
        device const float *db_t = db + ulong(t) * 96u;
        float g = -a_exp * nc_softplus(db_t[h] + dt_b);
        s *= exp(g);

        for (uint r = 0; r < 3u; ++r) {
            device const float *kp = qkv_t + 3072u + (h * 3u + r) * 128u + lane * 4u;
            float4 kv = *(device const float4 *)kp;
            float kn2 = simd_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            kv *= rsqrt(kn2 + 1e-6f);
            float v_pred = simd_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
            float v_val = qkv_t[12288u + (h * 3u + r) * 64u + v_row];
            float beta = nc_sigmoid(db_t[24u + h * 3u + r]);
            float delta = (v_val - v_pred) * beta;
            s += delta * kv;
        }

        device const float *qp = qkv_t + h * 128u + lane * 4u;
        float4 qv = *(device const float4 *)qp;
        float qn2 = simd_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        qv *= rsqrt(qn2 + 1e-6f) * 0.08838834764831845f;
        float o = simd_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0u) {
            O_buf[ulong(t) * 1536u + h * 64u + v_row] = o;
        }
    }
    *(device float4 *)Sp = s;
}

kernel void nc_mqa_kv_write_pf_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device half *k_cache [[buffer(2)]],
    device half *v_cache [[buffer(3)]],
    device const uint *tok_slots [[buffer(4)]],
    device const uint *tok_pos [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], max_ctx = cfg[1];
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 256u || t >= T) return;
    uint slot = tok_slots[t];
    uint pos = tok_pos[t];
    ulong src = ulong(t) * 4608u;
    ulong dst = (ulong(slot) * max_ctx + pos) * 256u + d;
    k_cache[dst] = half(qkv[src + 4096u + d]);
    v_cache[dst] = half(qkv[src + 4352u + d]);
}

kernel void nc_mqa_attn_pf_batch(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *out [[buffer(4)]],
    device const uint *tok_slots [[buffer(5)]],
    device const uint *tok_pos [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint max_ctx = cfg[0];
    uint h = tgpig.x;
    uint t = tgpig.y;
    uint slot = tok_slots[t];
    uint seq_len = tok_pos[t] + 1u;
    device const float *qp = qkv + ulong(t) * 4608u + h * 256u;
    device const half *kc = k_cache + ulong(slot) * max_ctx * 256u;
    device const half *vc = v_cache + ulong(slot) * max_ctx * 256u;

    float q0 = qp[lane * 8 + 0], q1 = qp[lane * 8 + 1], q2 = qp[lane * 8 + 2], q3 = qp[lane * 8 + 3];
    float q4 = qp[lane * 8 + 4], q5 = qp[lane * 8 + 5], q6 = qp[lane * 8 + 6], q7 = qp[lane * 8 + 7];
    const float sc = 0.0625f;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint s = sg; s < seq_len; s += 4u) {
        device const half *kp = kc + ulong(s) * 256u + lane * 8u;
        float dot = q0 * float(kp[0]) + q1 * float(kp[1]) + q2 * float(kp[2]) + q3 * float(kp[3])
                  + q4 * float(kp[4]) + q5 * float(kp[5]) + q6 * float(kp[6]) + q7 * float(kp[7]);
        float score = simd_sum(dot) * sc;
        float mn = max(m, score);
        float alpha = exp(m - mn);
        float p = exp(score - mn);
        l = l * alpha + p;
        device const half *vp = vc + ulong(s) * 256u + lane * 8u;
        o0 = o0 * alpha + p * float(vp[0]);
        o1 = o1 * alpha + p * float(vp[1]);
        o2 = o2 * alpha + p * float(vp[2]);
        o3 = o3 * alpha + p * float(vp[3]);
        o4 = o4 * alpha + p * float(vp[4]);
        o5 = o5 * alpha + p * float(vp[5]);
        o6 = o6 * alpha + p * float(vp[6]);
        o7 = o7 * alpha + p * float(vp[7]);
        m = mn;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 256];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_o[sg * 256 + lane * 8 + 0] = o0; sm_o[sg * 256 + lane * 8 + 1] = o1;
    sm_o[sg * 256 + lane * 8 + 2] = o2; sm_o[sg * 256 + lane * 8 + 3] = o3;
    sm_o[sg * 256 + lane * 8 + 4] = o4; sm_o[sg * 256 + lane * 8 + 5] = o5;
    sm_o[sg * 256 + lane * 8 + 6] = o6; sm_o[sg * 256 + lane * 8 + 7] = o7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float mg = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = exp(sm_m[0] - mg), w1 = exp(sm_m[1] - mg);
        float w2 = exp(sm_m[2] - mg), w3 = exp(sm_m[3] - mg);
        float inv_l = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
        device float *dst = out + ulong(t) * 4096u + h * 256u;
        for (uint d = tid; d < 256u; d += 128u) {
            float val = sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1
                      + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3;
            dst[d] = val * inv_l;
        }
    }
}
