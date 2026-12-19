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
    device const ushort *w0 = W + ulong(row0) * K;
    device const ushort *w1 = has1 ? (w0 + K) : w0;
    device const float *xp = X + ulong(tok) * K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        float4 xv = *(device const float4 *)(xp + k);
        ushort u0 = w0[k], u1 = w0[k + 1], u2 = w0[k + 2], u3 = w0[k + 3];
        a0 += bf16_to_f32(u0) * xv.x + bf16_to_f32(u1) * xv.y
            + bf16_to_f32(u2) * xv.z + bf16_to_f32(u3) * xv.w;
        if (has1) {
            ushort v0 = w1[k], v1 = w1[k + 1], v2 = w1[k + 2], v3 = w1[k + 3];
            a1 += bf16_to_f32(v0) * xv.x + bf16_to_f32(v1) * xv.y
                + bf16_to_f32(v2) * xv.z + bf16_to_f32(v3) * xv.w;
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
    device const ushort *w0 = W + ulong(row) * K;
    device const float *xp = X + ulong(tok) * K;
    float a = 0.0f;
    for (uint k = tid * 4; k < K; k += 512) {
        float4 xv = *(device const float4 *)(xp + k);
        a += bf16_to_f32(w0[k]) * xv.x + bf16_to_f32(w0[k + 1]) * xv.y
           + bf16_to_f32(w0[k + 2]) * xv.z + bf16_to_f32(w0[k + 3]) * xv.w;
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
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint row = tgpig;
    if (row >= N) return;
    device const ushort *w0 = W + ulong(row) * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = tid * 4; k < K; k += 512) {
        float w_0 = bf16_to_f32(w0[k]);
        float w_1 = bf16_to_f32(w0[k + 1]);
        float w_2 = bf16_to_f32(w0[k + 2]);
        float w_3 = bf16_to_f32(w0[k + 3]);
        {
            float4 xv = *(device const float4 *)(X + k);
            a0 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
        }
        if (T > 1) {
            float4 xv = *(device const float4 *)(X + ulong(1) * K + k);
            a1 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
        }
        if (T > 2) {
            float4 xv = *(device const float4 *)(X + ulong(2) * K + k);
            a2 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
        }
        if (T > 3) {
            float4 xv = *(device const float4 *)(X + ulong(3) * K + k);
            a3 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
        }
    }
    a0 = simd_sum(a0);
    if (T > 1) a1 = simd_sum(a1);
    if (T > 2) a2 = simd_sum(a2);
    if (T > 3) a3 = simd_sum(a3);
    threadgroup float sm[4][4];
    if (lane == 0) {
        sm[0][sg] = a0;
        sm[1][sg] = a1;
        sm[2][sg] = a2;
        sm[3][sg] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float tot = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
        if (act == 1) tot = nc_clamped_relu2(tot);
        Y[ulong(tid) * N + row] = tot;
    }
}

kernel void nc_matvec_bf16_multi(
    constant uint *cfg [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], T = cfg[2], act = cfg[3];
    uint row = tgpig * 4 + sg;
    if (row >= N) return;
    device const ushort *w0 = W + ulong(row) * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 4; k < K; k += 128) {
        float w_0 = bf16_to_f32(w0[k]);
        float w_1 = bf16_to_f32(w0[k + 1]);
        float w_2 = bf16_to_f32(w0[k + 2]);
        float w_3 = bf16_to_f32(w0[k + 3]);
        {
            float4 xv = *(device const float4 *)(X + k);
            a0 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
        }
        if (T > 1) {
            float4 xv = *(device const float4 *)(X + ulong(1) * K + k);
            a1 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
        }
        if (T > 2) {
            float4 xv = *(device const float4 *)(X + ulong(2) * K + k);
            a2 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
        }
        if (T > 3) {
            float4 xv = *(device const float4 *)(X + ulong(3) * K + k);
            a3 += w_0 * xv.x + w_1 * xv.y + w_2 * xv.z + w_3 * xv.w;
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
        half wv[16];
        device const ushort *wp = W + ulong(row_g) * K + b * 32 + h_w;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) wv[i] = half(bf16_to_f32(wp[i]));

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
        half d = W_sc[ulong(row_g) * nb + b];
        device const char4 *qp = (device const char4 *)(W_qs + ulong(row_g) * K + b * 32 + h_w);
        half4 v0 = half4(qp[0]) * d;
        half4 v1 = half4(qp[1]) * d;
        half4 v2 = half4(qp[2]) * d;
        half4 v3 = half4(qp[3]) * d;
        half wv[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
        };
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
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tgpig.x * 4 + sg) * 4;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    uint N = cfg[0];
    if (row0 >= N) return;

    threadgroup half2 lx[384];
    device const float *xp = lat_in + ulong(tok) * 768;
    for (uint i = tid; i < 384; i += 128) {
        lx[i] = half2(xp[2 * i], xp[2 * i + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int eid = topk_ids[ulong(tok) * 10 + slot];
    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w1_shard == 0 ? s0 : s1) + ed.w1_off;
    device const uchar *sb = (ed.w1s_shard == 0 ? s0 : s1) + ed.w1s_off;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint b_start = lane >> 1;
    uint half_b = (lane & 1u) * 8;
    for (uint b = b_start; b < 24; b += 16) {
        threadgroup const half2 *xb = lx + b * 16 + half_b;
        half2 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        half2 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            uint rr = row0 + r;
            float sc = e8m0_to_f32(sb[ulong(rr) * 24 + b]);
            device const ushort *wp = (device const ushort *)(wb + ulong(rr) * 384 + b * 16 + half_b);
            uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
            uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
            half2 d = E2M1_BYTE_LUT[b0.x] * x0 + E2M1_BYTE_LUT[b0.y] * x1
                    + E2M1_BYTE_LUT[b1.x] * x2 + E2M1_BYTE_LUT[b1.y] * x3
                    + E2M1_BYTE_LUT[b2.x] * x4 + E2M1_BYTE_LUT[b2.y] * x5
                    + E2M1_BYTE_LUT[b3.x] * x6 + E2M1_BYTE_LUT[b3.y] * x7;
            float val = float(d.x + d.y) * sc;
            if (r == 0) a0 += val;
            else if (r == 1) a1 += val;
            else if (r == 2) a2 += val;
            else a3 += val;
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0) {
        ulong dst = (ulong(tok) * 10 + slot) * 4096 + row0;
        moe_hid[dst + 0] = half(nc_clamped_relu2(a0));
        moe_hid[dst + 1] = half(nc_clamped_relu2(a1));
        moe_hid[dst + 2] = half(nc_clamped_relu2(a2));
        moe_hid[dst + 3] = half(nc_clamped_relu2(a3));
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
    uint row0 = (tgpig.x * 4 + sg) * 2;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    uint N = cfg[0];
    if (row0 >= N) return;

    int eid = topk_ids[ulong(tok) * 10 + slot];
    float tw = topk_w[ulong(tok) * 10 + slot];
    nc_expert_desc ed = descs[eid];
    device const uchar *wb = (ed.w2_shard == 0 ? s0 : s1) + ed.w2_off;
    device const uchar *sb = (ed.w2s_shard == 0 ? s0 : s1) + ed.w2s_off;
    device const half2 *xp = (device const half2 *)(moe_hid + (ulong(tok) * 10 + slot) * 4096);

    float a0 = 0.0f, a1 = 0.0f;
    uint b_start = lane >> 1;
    uint half_b = (lane & 1u) * 8;
    for (uint b = b_start; b < 128; b += 16) {
        device const half2 *xb = xp + b * 16 + half_b;
        half2 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        half2 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
        {
            float sc = e8m0_to_f32(sb[ulong(row0) * 128 + b]);
            device const ushort *wp = (device const ushort *)(wb + ulong(row0) * 2048 + b * 16 + half_b);
            uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
            uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
            half2 d = E2M1_BYTE_LUT[b0.x] * x0 + E2M1_BYTE_LUT[b0.y] * x1
                    + E2M1_BYTE_LUT[b1.x] * x2 + E2M1_BYTE_LUT[b1.y] * x3
                    + E2M1_BYTE_LUT[b2.x] * x4 + E2M1_BYTE_LUT[b2.y] * x5
                    + E2M1_BYTE_LUT[b3.x] * x6 + E2M1_BYTE_LUT[b3.y] * x7;
            a0 += float(d.x + d.y) * sc;
        }
        {
            float sc = e8m0_to_f32(sb[ulong(row0 + 1) * 128 + b]);
            device const ushort *wp = (device const ushort *)(wb + ulong(row0 + 1) * 2048 + b * 16 + half_b);
            uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
            uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
            half2 d = E2M1_BYTE_LUT[b0.x] * x0 + E2M1_BYTE_LUT[b0.y] * x1
                    + E2M1_BYTE_LUT[b1.x] * x2 + E2M1_BYTE_LUT[b1.y] * x3
                    + E2M1_BYTE_LUT[b2.x] * x4 + E2M1_BYTE_LUT[b2.y] * x5
                    + E2M1_BYTE_LUT[b3.x] * x6 + E2M1_BYTE_LUT[b3.y] * x7;
            a1 += float(d.x + d.y) * sc;
        }
    }
    a0 = simd_sum(a0) * tw;
    a1 = simd_sum(a1) * tw;
    if (lane == 0) {
        ulong dst = (ulong(tok) * 10 + slot) * 768 + row0;
        pair_out[dst + 0] = a0;
        pair_out[dst + 1] = a1;
    }
}

struct nc_small_exp {
    uint exp_id;
    uint count;
    uint p0;
    uint p1;
    uint p2;
    uint p3;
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
                if (u < 0) {
                    u = short(U++);
                    exp_to_u[e] = u;
                    groups[u].exp_id = uint(e);
                    groups[u].count = 1;
                    groups[u].p0 = p;
                    groups[u].p1 = 0;
                    groups[u].p2 = 0;
                    groups[u].p3 = 0;
                } else {
                    uint c = groups[u].count;
                    if (c == 1) groups[u].p1 = p;
                    else if (c == 2) groups[u].p2 = p;
                    else groups[u].p3 = p;
                    groups[u].count = c + 1;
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
            if (u < 0) {
                u = short(U++);
                exp_to_u[e] = u;
                groups[u].exp_id = uint(e);
                groups[u].count = 1;
                groups[u].p0 = p;
                groups[u].p1 = 0;
                groups[u].p2 = 0;
                groups[u].p3 = 0;
            } else {
                uint c = groups[u].count;
                if (c == 1) groups[u].p1 = p;
                else if (c == 2) groups[u].p2 = p;
                else groups[u].p3 = p;
                groups[u].count = c + 1;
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
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tgpig.x * 4 + sg) * 2;
    uint N = cfg[0];
    if (row0 >= N) return;

    nc_small_exp g = groups[tgpig.y];
    uint cnt = g.count;
    uint p0 = g.p0, p1 = g.p1, p2 = g.p2, p3 = g.p3;

    threadgroup half2 lx0[384];
    threadgroup half2 lx1[384];
    threadgroup half2 lx2[384];
    threadgroup half2 lx3[384];
    {
        device const float *xp = lat_in + ulong(p0 / 10u) * 768;
        for (uint i = tid; i < 384; i += 128) lx0[i] = half2(xp[2 * i], xp[2 * i + 1]);
    }
    if (cnt > 1) {
        device const float *xp = lat_in + ulong(p1 / 10u) * 768;
        for (uint i = tid; i < 384; i += 128) lx1[i] = half2(xp[2 * i], xp[2 * i + 1]);
    }
    if (cnt > 2) {
        device const float *xp = lat_in + ulong(p2 / 10u) * 768;
        for (uint i = tid; i < 384; i += 128) lx2[i] = half2(xp[2 * i], xp[2 * i + 1]);
    }
    if (cnt > 3) {
        device const float *xp = lat_in + ulong(p3 / 10u) * 768;
        for (uint i = tid; i < 384; i += 128) lx3[i] = half2(xp[2 * i], xp[2 * i + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    nc_expert_desc ed = descs[g.exp_id];
    device const uchar *wb = (ed.w1_shard == 0 ? s0 : s1) + ed.w1_off;
    device const uchar *sb = (ed.w1s_shard == 0 ? s0 : s1) + ed.w1s_off;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    uint b_start = lane >> 1;
    uint half_b = (lane & 1u) * 8;
    for (uint b = b_start; b < 24; b += 16) {
        uint xoff = b * 16 + half_b;
        {
            float sc = e8m0_to_f32(sb[ulong(row0) * 24 + b]);
            device const ushort *wp = (device const ushort *)(wb + ulong(row0) * 384 + b * 16 + half_b);
            uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
            uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
            half2 w0 = E2M1_BYTE_LUT[b0.x], w1 = E2M1_BYTE_LUT[b0.y];
            half2 w2 = E2M1_BYTE_LUT[b1.x], w3 = E2M1_BYTE_LUT[b1.y];
            half2 w4 = E2M1_BYTE_LUT[b2.x], w5 = E2M1_BYTE_LUT[b2.y];
            half2 w6 = E2M1_BYTE_LUT[b3.x], w7 = E2M1_BYTE_LUT[b3.y];
            {
                threadgroup const half2 *xb = lx0 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a00 += float(d.x + d.y) * sc;
            }
            if (cnt > 1) {
                threadgroup const half2 *xb = lx1 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a01 += float(d.x + d.y) * sc;
            }
            if (cnt > 2) {
                threadgroup const half2 *xb = lx2 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a02 += float(d.x + d.y) * sc;
            }
            if (cnt > 3) {
                threadgroup const half2 *xb = lx3 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a03 += float(d.x + d.y) * sc;
            }
        }
        {
            float sc = e8m0_to_f32(sb[ulong(row0 + 1) * 24 + b]);
            device const ushort *wp = (device const ushort *)(wb + ulong(row0 + 1) * 384 + b * 16 + half_b);
            uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
            uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
            half2 w0 = E2M1_BYTE_LUT[b0.x], w1 = E2M1_BYTE_LUT[b0.y];
            half2 w2 = E2M1_BYTE_LUT[b1.x], w3 = E2M1_BYTE_LUT[b1.y];
            half2 w4 = E2M1_BYTE_LUT[b2.x], w5 = E2M1_BYTE_LUT[b2.y];
            half2 w6 = E2M1_BYTE_LUT[b3.x], w7 = E2M1_BYTE_LUT[b3.y];
            {
                threadgroup const half2 *xb = lx0 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a10 += float(d.x + d.y) * sc;
            }
            if (cnt > 1) {
                threadgroup const half2 *xb = lx1 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a11 += float(d.x + d.y) * sc;
            }
            if (cnt > 2) {
                threadgroup const half2 *xb = lx2 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a12 += float(d.x + d.y) * sc;
            }
            if (cnt > 3) {
                threadgroup const half2 *xb = lx3 + xoff;
                half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                        + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
                a13 += float(d.x + d.y) * sc;
            }
        }
    }
    a00 = simd_sum(a00); a10 = simd_sum(a10);
    if (lane == 0) {
        ulong dst = ulong(p0) * 4096 + row0;
        moe_hid[dst + 0] = half(nc_clamped_relu2(a00));
        moe_hid[dst + 1] = half(nc_clamped_relu2(a10));
    }
    if (cnt > 1) {
        a01 = simd_sum(a01); a11 = simd_sum(a11);
        if (lane == 0) {
            ulong dst = ulong(p1) * 4096 + row0;
            moe_hid[dst + 0] = half(nc_clamped_relu2(a01));
            moe_hid[dst + 1] = half(nc_clamped_relu2(a11));
        }
    }
    if (cnt > 2) {
        a02 = simd_sum(a02); a12 = simd_sum(a12);
        if (lane == 0) {
            ulong dst = ulong(p2) * 4096 + row0;
            moe_hid[dst + 0] = half(nc_clamped_relu2(a02));
            moe_hid[dst + 1] = half(nc_clamped_relu2(a12));
        }
    }
    if (cnt > 3) {
        a03 = simd_sum(a03); a13 = simd_sum(a13);
        if (lane == 0) {
            ulong dst = ulong(p3) * 4096 + row0;
            moe_hid[dst + 0] = half(nc_clamped_relu2(a03));
            moe_hid[dst + 1] = half(nc_clamped_relu2(a13));
        }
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
    uint row = tgpig.x * 4 + sg;
    uint N = cfg[0];
    if (row >= N) return;

    nc_small_exp g = groups[tgpig.y];
    uint cnt = g.count;
    uint p0 = g.p0, p1 = g.p1, p2 = g.p2, p3 = g.p3;
    nc_expert_desc ed = descs[g.exp_id];
    device const uchar *wb = (ed.w2_shard == 0 ? s0 : s1) + ed.w2_off;
    device const uchar *sb = (ed.w2s_shard == 0 ? s0 : s1) + ed.w2s_off;
    device const half2 *xp0 = (device const half2 *)(moe_hid + ulong(p0) * 4096);
    device const half2 *xp1 = (device const half2 *)(moe_hid + ulong(p1) * 4096);
    device const half2 *xp2 = (device const half2 *)(moe_hid + ulong(p2) * 4096);
    device const half2 *xp3 = (device const half2 *)(moe_hid + ulong(p3) * 4096);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint b_start = lane >> 1;
    uint half_b = (lane & 1u) * 8;
    for (uint b = b_start; b < 128; b += 16) {
        uint xoff = b * 16 + half_b;
        float sc = e8m0_to_f32(sb[ulong(row) * 128 + b]);
        device const ushort *wp = (device const ushort *)(wb + ulong(row) * 2048 + b * 16 + half_b);
        uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
        uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
        half2 w0 = E2M1_BYTE_LUT[b0.x], w1 = E2M1_BYTE_LUT[b0.y];
        half2 w2 = E2M1_BYTE_LUT[b1.x], w3 = E2M1_BYTE_LUT[b1.y];
        half2 w4 = E2M1_BYTE_LUT[b2.x], w5 = E2M1_BYTE_LUT[b2.y];
        half2 w6 = E2M1_BYTE_LUT[b3.x], w7 = E2M1_BYTE_LUT[b3.y];
        {
            device const half2 *xb = xp0 + xoff;
            half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                    + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
            a0 += float(d.x + d.y) * sc;
        }
        if (cnt > 1) {
            device const half2 *xb = xp1 + xoff;
            half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                    + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
            a1 += float(d.x + d.y) * sc;
        }
        if (cnt > 2) {
            device const half2 *xb = xp2 + xoff;
            half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                    + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
            a2 += float(d.x + d.y) * sc;
        }
        if (cnt > 3) {
            device const half2 *xb = xp3 + xoff;
            half2 d = w0 * xb[0] + w1 * xb[1] + w2 * xb[2] + w3 * xb[3]
                    + w4 * xb[4] + w5 * xb[5] + w6 * xb[6] + w7 * xb[7];
            a3 += float(d.x + d.y) * sc;
        }
    }
    a0 = simd_sum(a0) * topk_w[p0];
    if (lane == 0) pair_out[ulong(p0) * 768 + row] = a0;
    if (cnt > 1) {
        a1 = simd_sum(a1) * topk_w[p1];
        if (lane == 0) pair_out[ulong(p1) * 768 + row] = a1;
    }
    if (cnt > 2) {
        a2 = simd_sum(a2) * topk_w[p2];
        if (lane == 0) pair_out[ulong(p2) * 768 + row] = a2;
    }
    if (cnt > 3) {
        a3 = simd_sum(a3) * topk_w[p3];
        if (lane == 0) pair_out[ulong(p3) * 768 + row] = a3;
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
    uint r_w = tid >> 1, h_w = (tid & 1u) * 8;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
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
    for (uint b = 0; b < 24; ++b) {
        half sc = half(e8m0_to_f32(sb_ptr[ulong(row_g) * 24 + b]));
        device const ushort *wp = (device const ushort *)(wb + ulong(row_g) * 384 + b * 16 + h_w);
        uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
        uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
        half2 w0 = E2M1_BYTE_LUT[b0.x] * sc, w1 = E2M1_BYTE_LUT[b0.y] * sc;
        half2 w2 = E2M1_BYTE_LUT[b1.x] * sc, w3 = E2M1_BYTE_LUT[b1.y] * sc;
        half2 w4 = E2M1_BYTE_LUT[b2.x] * sc, w5 = E2M1_BYTE_LUT[b2.y] * sc;
        half2 w6 = E2M1_BYTE_LUT[b3.x] * sc, w7 = E2M1_BYTE_LUT[b3.y] * sc;
        half wv[16] = {
            w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y,
            w4.x, w4.y, w5.x, w5.y, w6.x, w6.y, w7.x, w7.y
        };
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (ok_x) {
            device const half4 *xp = (device const half4 *)(lat_sorted + ulong(p0 + r_x) * 768 + b * 32 + q_x * 8);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_base = h_w * 2;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = k_base + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sbp = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
        sbp[0] = x0; sbp[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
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
    uint r_w = tid >> 1, h_w = (tid & 1u) * 8;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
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
    for (uint b = 0; b < 128; ++b) {
        half sc = half(e8m0_to_f32(sb_ptr[ulong(row_g) * 128 + b]));
        device const ushort *wp = (device const ushort *)(wb + ulong(row_g) * 2048 + b * 16 + h_w);
        uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
        uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
        half2 w0 = E2M1_BYTE_LUT[b0.x] * sc, w1 = E2M1_BYTE_LUT[b0.y] * sc;
        half2 w2 = E2M1_BYTE_LUT[b1.x] * sc, w3 = E2M1_BYTE_LUT[b1.y] * sc;
        half2 w4 = E2M1_BYTE_LUT[b2.x] * sc, w5 = E2M1_BYTE_LUT[b2.y] * sc;
        half2 w6 = E2M1_BYTE_LUT[b3.x] * sc, w7 = E2M1_BYTE_LUT[b3.y] * sc;
        half wv[16] = {
            w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y,
            w4.x, w4.y, w5.x, w5.y, w6.x, w6.y, w7.x, w7.y
        };
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (ok_x) {
            device const half4 *xp = (device const half4 *)(moe_hid_sorted + ulong(p0 + r_x) * 4096 + b * 32 + q_x * 8);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_base = h_w * 2;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = k_base + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sbp = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
        sbp[0] = x0; sbp[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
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
    uint in_w = tid >> 3, lx_w = tid & 7u;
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
    for (uint b = 0; b < 24; ++b) {
        half sc = half(e8m0_to_f32(sb_ptr[ulong(row_g) * 24 + b]));
        device const ushort *wp = (device const ushort *)(wb + ulong(row_g) * 384 + b * 16);
        half wv[32];
        #pragma unroll
        for (uint u = 0; u < 8; ++u) {
            uchar2 bp = as_type<uchar2>(wp[u]);
            half2 v0 = E2M1_BYTE_LUT[bp.x] * sc;
            half2 v1 = E2M1_BYTE_LUT[bp.y] * sc;
            wv[u * 4 + 0] = v0.x; wv[u * 4 + 1] = v0.y;
            wv[u * 4 + 2] = v1.x; wv[u * 4 + 3] = v1.y;
        }
        half4 xv = half4(0.0h);
        if (ok_x) {
            xv = *(device const half4 *)(lat_sorted + ulong(p0 + r_x) * 768 + b * 32 + q_x * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 32; ++k) {
            *(sa + ((k >> 3) * 16 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[k];
        }
        *(threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8 + k_sub) = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + simd * 4 * 64;
        threadgroup const half *lsmb = sb;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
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

    uint r_w = tid >> 1, h_w = (tid & 1u) * 8;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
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
    for (uint b = 0; b < 128; ++b) {
        half sc = half(e8m0_to_f32(sb_ptr[ulong(row_g) * 128 + b]));
        device const ushort *wp = (device const ushort *)(wb + ulong(row_g) * 2048 + b * 16 + h_w);
        uchar2 b0 = as_type<uchar2>(wp[0]), b1 = as_type<uchar2>(wp[1]);
        uchar2 b2 = as_type<uchar2>(wp[2]), b3 = as_type<uchar2>(wp[3]);
        half2 w0 = E2M1_BYTE_LUT[b0.x] * sc, w1 = E2M1_BYTE_LUT[b0.y] * sc;
        half2 w2 = E2M1_BYTE_LUT[b1.x] * sc, w3 = E2M1_BYTE_LUT[b1.y] * sc;
        half2 w4 = E2M1_BYTE_LUT[b2.x] * sc, w5 = E2M1_BYTE_LUT[b2.y] * sc;
        half2 w6 = E2M1_BYTE_LUT[b3.x] * sc, w7 = E2M1_BYTE_LUT[b3.y] * sc;
        half wv[16] = {
            w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y,
            w4.x, w4.y, w5.x, w5.y, w6.x, w6.y, w7.x, w7.y
        };
        half4 xv = half4(0.0h);
        if (ok_x) {
            xv = *(device const half4 *)(moe_hid_sorted + ulong(p0 + r_x) * 4096 + b * 32 + q_x * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_base = h_w * 2;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = k_base + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        *(threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8 + k_sub) = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + simd * 2 * 64;
        threadgroup const half *lsmb = sb;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[2], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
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
