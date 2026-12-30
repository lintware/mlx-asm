#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint FC_EPILOGUE [[function_constant(0)]];

struct block_q8_0 {
    half d;
    char qs[32];
};

struct block_q4_0 {
    half d;
    uchar qs[16];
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

static inline ushort mma_fm(ushort l) {
    return ((l >> 2) & 4) + ((l >> 1) & 3);
}

static inline ushort mma_fn(ushort l) {
    return ((l >> 2) & 2) * 2 + (l & 1) * 2;
}

static inline half2 q4a_deq2_h2(uint b, half s, half m) {
    ushort2 h = ushort2(((b << 6u) & 0x03C0u) | 0x3C00u, ((b << 2u) & 0x03C0u) | 0x3C00u);
    return fma(as_type<half2>(h), s, m);
}

static inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float gelu_tanh_f(float x) {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static inline float erf_approx_f(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float r = 1.0f - p * exp(-ax * ax);
    return x >= 0.0f ? r : -r;
}

static inline float gelu_exact_f(float x) {
    return 0.5f * x * (1.0f + erf_approx_f(x * 0.70710678118654752440f));
}

static inline float apply_epilogue(float v, float bias_v) {
    v += bias_v;
    if (FC_EPILOGUE == 1u) return gelu_exact_f(v);
    if (FC_EPILOGUE == 2u) return gelu_tanh_f(v);
    if (FC_EPILOGUE == 3u) return max(v, 0.0f);
    return v;
}

static inline void k4_scale_min(uint j, device const uchar *sc, thread float &d, thread float &m, float gd, float gm) {
    uchar sv, mv;
    if (j < 4u) {
        sv = sc[j] & 63u;
        mv = sc[j + 4u] & 63u;
    } else {
        sv = (sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6) << 4);
        mv = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
    }
    d = gd * float(sv);
    m = gm * float(mv);
}

static inline float q4a_dot8_h(uint w, float4 x0, float4 x1, half2 dm) {
    half s = dm.x * 16.0h;
    half m = fma(-16.0h, dm.x, dm.y);
    half4 w0 = fma(as_type<half4>(ushort4(
        ((w << 6u) & 0x03C0u) | 0x3C00u,
        ((w << 2u) & 0x03C0u) | 0x3C00u,
        ((w >> 2u) & 0x03C0u) | 0x3C00u,
        ((w >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    uint wh = w >> 16u;
    half4 w1 = fma(as_type<half4>(ushort4(
        ((wh << 6u) & 0x03C0u) | 0x3C00u,
        ((wh << 2u) & 0x03C0u) | 0x3C00u,
        ((wh >> 2u) & 0x03C0u) | 0x3C00u,
        ((wh >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    return dot(float4(w0), x0) + dot(float4(w1), x1);
}

static inline float q4a_dot16_ns(uint2 w2, float4 v0, float4 v1, float4 v2, float4 v3, float xsum, half2 dm) {
    uint lo0 = w2.x & 0xFFFFu, hi0 = w2.x >> 16u;
    uint lo1 = w2.y & 0xFFFFu, hi1 = w2.y >> 16u;
    float4 a0 = float4(float(lo0 & 0x000Fu), float(lo0 & 0x00F0u), float(lo0 & 0x0F00u), float(lo0 & 0xF000u));
    float4 a1 = float4(float(hi0 & 0x000Fu), float(hi0 & 0x00F0u), float(hi0 & 0x0F00u), float(hi0 & 0xF000u));
    float4 a2 = float4(float(lo1 & 0x000Fu), float(lo1 & 0x00F0u), float(lo1 & 0x0F00u), float(lo1 & 0xF000u));
    float4 a3 = float4(float(hi1 & 0x000Fu), float(hi1 & 0x00F0u), float(hi1 & 0x0F00u), float(hi1 & 0xF000u));
    float s = (dot(a0, v0) + dot(a1, v1)) + (dot(a2, v2) + dot(a3, v3));
    return fma(s, float(dm.x), xsum * float(dm.y));
}

static inline float q4a_dot16_h(uint2 w2, float4 x0, float4 x1, float4 x2, float4 x3, half2 dm) {
    half s = dm.x * 16.0h;
    half m = fma(-16.0h, dm.x, dm.y);
    uint a = w2.x;
    half4 w0 = fma(as_type<half4>(ushort4(((a << 6u) & 0x03C0u) | 0x3C00u, ((a << 2u) & 0x03C0u) | 0x3C00u,
                                          ((a >> 2u) & 0x03C0u) | 0x3C00u, ((a >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    uint ah = a >> 16u;
    half4 w1 = fma(as_type<half4>(ushort4(((ah << 6u) & 0x03C0u) | 0x3C00u, ((ah << 2u) & 0x03C0u) | 0x3C00u,
                                          ((ah >> 2u) & 0x03C0u) | 0x3C00u, ((ah >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    uint b = w2.y;
    half4 w2v = fma(as_type<half4>(ushort4(((b << 6u) & 0x03C0u) | 0x3C00u, ((b << 2u) & 0x03C0u) | 0x3C00u,
                                           ((b >> 2u) & 0x03C0u) | 0x3C00u, ((b >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    uint bh = b >> 16u;
    half4 w3 = fma(as_type<half4>(ushort4(((bh << 6u) & 0x03C0u) | 0x3C00u, ((bh << 2u) & 0x03C0u) | 0x3C00u,
                                          ((bh >> 2u) & 0x03C0u) | 0x3C00u, ((bh >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    return (dot(float4(w0), x0) + dot(float4(w1), x1)) + (dot(float4(w2v), x2) + dot(float4(w3), x3));
}

static inline float q8_quarter_dot(device const block_q8_0 &blk, uint iq, float4 x0, float4 x1) {
    device const char2 *q2 = (device const char2 *)(blk.qs + iq * 8u);
    float4 w0 = float4(q2[0].x, q2[0].y, q2[1].x, q2[1].y);
    float4 w1 = float4(q2[2].x, q2[2].y, q2[3].x, q2[3].y);
    return float(blk.d) * (dot(w0, x0) + dot(w1, x1));
}

static inline float q4_0_half_dot(device const block_q4_0 &blk, uint ih, float4 x0, float4 x1, float4 x2, float4 x3) {
    device const uchar2 *q2 = (device const uchar2 *)(blk.qs + ih * 8u);
    uchar4 b0 = uchar4(q2[0].x, q2[0].y, q2[1].x, q2[1].y);
    uchar4 b1 = uchar4(q2[2].x, q2[2].y, q2[3].x, q2[3].y);
    float4 lo0 = float4(b0 & 0x0Fu) - 8.0f;
    float4 lo1 = float4(b1 & 0x0Fu) - 8.0f;
    float4 hi0 = float4(b0 >> 4) - 8.0f;
    float4 hi1 = float4(b1 >> 4) - 8.0f;
    return float(blk.d) * (dot(lo0, x0) + dot(lo1, x1) + dot(hi0, x2) + dot(hi1, x3));
}

static inline float q4_k_lane_dot(device const block_q4_K &blk, uint j, uint l, float4 x0, float4 x1, float s0, float s1) {
    float gd = float(blk.d);
    float gm = float(blk.dmin);
    float d1, m1, d2, m2;
    if (j < 2u) {
        ushort sd = *(device const ushort *)(blk.scales + j * 2u);
        ushort sm = *(device const ushort *)(blk.scales + 4u + j * 2u);
        d1 = gd * float(sd & 63u);
        d2 = gd * float((sd >> 8) & 63u);
        m1 = gm * float(sm & 63u);
        m2 = gm * float((sm >> 8) & 63u);
    } else {
        uint o = (j - 2u) * 2u;
        ushort slo = *(device const ushort *)(blk.scales + 8u + o);
        ushort shd = *(device const ushort *)(blk.scales + o);
        ushort shm = *(device const ushort *)(blk.scales + 4u + o);
        d1 = gd * float((slo & 0x0Fu) | ((shd & 0xC0u) >> 2));
        m1 = gm * float(((slo >> 4) & 0x0Fu) | ((shm & 0xC0u) >> 2));
        d2 = gd * float(((slo >> 8) & 0x0Fu) | ((shd >> 10) & 0x30u));
        m2 = gm * float(((slo >> 12) & 0x0Fu) | ((shm >> 10) & 0x30u));
    }
    uchar4 q = *(device const uchar4 *)(blk.qs + j * 32u + l);
    return fma(d1, dot(float4(q & 0x0Fu), x0), fma(-m1, s0, fma(d2, dot(float4(q >> 4), x1), -m2 * s1)));
}

static inline void q4_k_scales(device const block_q4_K &blk, uint j,
                               thread float &d1, thread float &m1, thread float &d2, thread float &m2) {
    float gd = float(blk.d);
    float gm = float(blk.dmin);
    if (j < 2u) {
        ushort sd = *(device const ushort *)(blk.scales + j * 2u);
        ushort sm = *(device const ushort *)(blk.scales + 4u + j * 2u);
        d1 = gd * float(sd & 63u);
        d2 = gd * float((sd >> 8) & 63u);
        m1 = gm * float(sm & 63u);
        m2 = gm * float((sm >> 8) & 63u);
    } else {
        uint o = (j - 2u) * 2u;
        ushort slo = *(device const ushort *)(blk.scales + 8u + o);
        ushort shd = *(device const ushort *)(blk.scales + o);
        ushort shm = *(device const ushort *)(blk.scales + 4u + o);
        d1 = gd * float((slo & 0x0Fu) | ((shd & 0xC0u) >> 2));
        m1 = gm * float(((slo >> 4) & 0x0Fu) | ((shm & 0xC0u) >> 2));
        d2 = gd * float(((slo >> 8) & 0x0Fu) | ((shd >> 10) & 0x30u));
        m2 = gm * float(((slo >> 12) & 0x0Fu) | ((shm >> 10) & 0x30u));
    }
}

static inline float q6_k_lane8_dot_s(device const block_q6_K &blk, uint half_idx, uint l,
                                     float2 x0, float2 x1, float2 x2, float2 x3,
                                     float m0, float m1, float m2, float m3) {
    device const uchar *ql = blk.ql + half_idx * 64u;
    device const uchar *qh = blk.qh + half_idx * 32u;
    device const char *sc = blk.scales + half_idx * 8u + (l >> 4);
    ushort ql0 = *(device const ushort *)(ql + l);
    ushort ql1 = *(device const ushort *)(ql + 32u + l);
    ushort qhv = *(device const ushort *)(qh + l);
    float d0 = fma(float((ql0 & 0x0Fu) | ((qhv & 0x03u) << 4)), x0.x,
               fma(float(((ql0 >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4)), x0.y, m0));
    float d1 = fma(float((ql1 & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4)), x1.x,
               fma(float(((ql1 >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4)), x1.y, m1));
    float d2 = fma(float(((ql0 >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4)), x2.x,
               fma(float(((ql0 >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4)), x2.y, m2));
    float d3 = fma(float(((ql1 >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4)), x3.x,
               fma(float(((ql1 >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4)), x3.y, m3));
    return float(blk.d) * fma(float(sc[0]), d0, fma(float(sc[2]), d1, fma(float(sc[4]), d2, float(sc[6]) * d3)));
}

static inline float q6_k_lane16_dot_s(device const block_q6_K &blk, uint half_idx, uint l,
                                      float4 x0, float4 x1, float4 x2, float4 x3,
                                      float m0, float m1, float m2, float m3) {
    device const ushort *p_ql0 = (device const ushort *)(blk.ql + half_idx * 64u + l);
    device const ushort *p_ql1 = p_ql0 + 16u;
    device const ushort *p_qh  = (device const ushort *)(blk.qh + half_idx * 32u + l);
    device const char *sc = blk.scales + half_idx * 8u + (l >> 4);
    ushort a0 = p_ql0[0], a1 = p_ql0[1];
    ushort b0 = p_ql1[0], b1 = p_ql1[1];
    ushort h0 = p_qh[0],  h1 = p_qh[1];
    float4 q0 = float4(
        float((a0 & 0x0Fu) | ((h0 & 0x03u) << 4)),
        float(((a0 >> 8) & 0x0Fu) | (((h0 >> 8) & 0x03u) << 4)),
        float((a1 & 0x0Fu) | ((h1 & 0x03u) << 4)),
        float(((a1 >> 8) & 0x0Fu) | (((h1 >> 8) & 0x03u) << 4)));
    float4 q1 = float4(
        float((b0 & 0x0Fu) | (((h0 >> 2) & 0x03u) << 4)),
        float(((b0 >> 8) & 0x0Fu) | (((h0 >> 10) & 0x03u) << 4)),
        float((b1 & 0x0Fu) | (((h1 >> 2) & 0x03u) << 4)),
        float(((b1 >> 8) & 0x0Fu) | (((h1 >> 10) & 0x03u) << 4)));
    float4 q2 = float4(
        float(((a0 >> 4) & 0x0Fu) | (((h0 >> 4) & 0x03u) << 4)),
        float(((a0 >> 12) & 0x0Fu) | (((h0 >> 12) & 0x03u) << 4)),
        float(((a1 >> 4) & 0x0Fu) | (((h1 >> 4) & 0x03u) << 4)),
        float(((a1 >> 12) & 0x0Fu) | (((h1 >> 12) & 0x03u) << 4)));
    float4 q3 = float4(
        float(((b0 >> 4) & 0x0Fu) | (((h0 >> 6) & 0x03u) << 4)),
        float(((b0 >> 12) & 0x0Fu) | (((h0 >> 14) & 0x03u) << 4)),
        float(((b1 >> 4) & 0x0Fu) | (((h1 >> 6) & 0x03u) << 4)),
        float(((b1 >> 12) & 0x0Fu) | (((h1 >> 14) & 0x03u) << 4)));
    float d0 = dot(q0, x0) + m0;
    float d1 = dot(q1, x1) + m1;
    float d2 = dot(q2, x2) + m2;
    float d3 = dot(q3, x3) + m3;
    return float(blk.d) * fma(float(sc[0]), d0, fma(float(sc[2]), d1, fma(float(sc[4]), d2, float(sc[6]) * d3)));
}

static inline float q6_k_lane8_dot(device const block_q6_K &blk, uint half_idx, uint l,
                                   float2 x0, float2 x1, float2 x2, float2 x3) {
    return q6_k_lane8_dot_s(blk, half_idx, l, x0, x1, x2, x3,
                            -32.0f * (x0.x + x0.y), -32.0f * (x1.x + x1.y),
                            -32.0f * (x2.x + x2.y), -32.0f * (x3.x + x3.y));
}

static inline void deq16_q4a_h(uint2 w2, half2 dm, thread half out[16]) {
    half s = dm.x * 16.0h;
    half m = fma(-16.0h, dm.x, dm.y);
    uint a = w2.x, ah = a >> 16u, b = w2.y, bh = b >> 16u;
    half4 r0 = fma(as_type<half4>(ushort4(((a << 6u) & 0x03C0u) | 0x3C00u, ((a << 2u) & 0x03C0u) | 0x3C00u,
                                          ((a >> 2u) & 0x03C0u) | 0x3C00u, ((a >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    half4 r1 = fma(as_type<half4>(ushort4(((ah << 6u) & 0x03C0u) | 0x3C00u, ((ah << 2u) & 0x03C0u) | 0x3C00u,
                                          ((ah >> 2u) & 0x03C0u) | 0x3C00u, ((ah >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    half4 r2 = fma(as_type<half4>(ushort4(((b << 6u) & 0x03C0u) | 0x3C00u, ((b << 2u) & 0x03C0u) | 0x3C00u,
                                          ((b >> 2u) & 0x03C0u) | 0x3C00u, ((b >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    half4 r3 = fma(as_type<half4>(ushort4(((bh << 6u) & 0x03C0u) | 0x3C00u, ((bh << 2u) & 0x03C0u) | 0x3C00u,
                                          ((bh >> 2u) & 0x03C0u) | 0x3C00u, ((bh >> 6u) & 0x03C0u) | 0x3C00u)), s, m);
    out[ 0]=r0.x; out[ 1]=r0.y; out[ 2]=r0.z; out[ 3]=r0.w;
    out[ 4]=r1.x; out[ 5]=r1.y; out[ 6]=r1.z; out[ 7]=r1.w;
    out[ 8]=r2.x; out[ 9]=r2.y; out[10]=r2.z; out[11]=r2.w;
    out[12]=r3.x; out[13]=r3.y; out[14]=r3.z; out[15]=r3.w;
}

static inline void deq16_q8_h(device const block_q8_0 &blk, uint h_w, thread half out[16]) {
    half d = blk.d;
    device const char2 *q2 = (device const char2 *)(blk.qs + h_w);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        char2 c = q2[i];
        out[2u * i + 0u] = half(c.x) * d;
        out[2u * i + 1u] = half(c.y) * d;
    }
}

static inline void deq16_q4_k_h(device const block_q4_K &blk, uint sb, uint h_w, thread half out[16]) {
    float df, mf;
    k4_scale_min(sb, blk.scales, df, mf, float(blk.d), float(blk.dmin));
    half dh = half(df);
    half mh = half(-mf);
    uint jj = sb >> 1;
    uint is_hi = sb & 1u;
    uint4 q4 = *(device const uint4 *)(blk.qs + jj * 32u + h_w);
    #pragma unroll
    for (uint wi = 0u; wi < 4u; ++wi) {
        uint v = q4[wi];
        if (is_hi) {
            out[wi * 4u + 0u] = fma(half((v >>  4) & 0x0Fu), dh, mh);
            out[wi * 4u + 1u] = fma(half((v >> 12) & 0x0Fu), dh, mh);
            out[wi * 4u + 2u] = fma(half((v >> 20) & 0x0Fu), dh, mh);
            out[wi * 4u + 3u] = fma(half((v >> 28) & 0x0Fu), dh, mh);
        } else {
            out[wi * 4u + 0u] = fma(half((v >>  0) & 0x0Fu), dh, mh);
            out[wi * 4u + 1u] = fma(half((v >>  8) & 0x0Fu), dh, mh);
            out[wi * 4u + 2u] = fma(half((v >> 16) & 0x0Fu), dh, mh);
            out[wi * 4u + 3u] = fma(half((v >> 24) & 0x0Fu), dh, mh);
        }
    }
}

static inline void deq16_q6_k_h(device const block_q6_K &blk, uint sb, uint h_w, thread half out[16]) {
    uint half_idx = sb >> 2;
    uint quad = sb & 3u;
    uint is = h_w >> 4;
    half sc = half(float(blk.d) * float(blk.scales[half_idx * 8u + is + quad * 2u]));
    device const ushort *qlp = (device const ushort *)(blk.ql + half_idx * 64u + ((quad & 1u) * 32u) + h_w);
    device const ushort *qhp = (device const ushort *)(blk.qh + half_idx * 32u + h_w);
    uint ql_sh = (quad >= 2u) ? 4u : 0u;
    uint qh_sh = quad * 2u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        ushort lv = qlp[i];
        ushort hv = qhp[i];
        int q0 = int((((lv >> ql_sh) & 0x0Fu) | (((hv >> qh_sh) & 3u) << 4))) - 32;
        int q1 = int(((((lv >> 8) >> ql_sh) & 0x0Fu) | ((((hv >> 8) >> qh_sh) & 3u) << 4))) - 32;
        out[2u * i + 0u] = half(q0) * sc;
        out[2u * i + 1u] = half(q1) * sc;
    }
}

struct LoaderQ4A {
    device const uint2 *wq_s;
    device const half2 *wd_s;
    uint half_flag;
    LoaderQ4A(device const uchar *W, uint N, uint K, uint row_g, uint hf)
        : wq_s((device const uint2 *)W + ulong(row_g >> 5) * (K >> 6) * 128u + ulong(row_g & 31u) * 4u + hf),
          wd_s((device const half2 *)(W + ulong((N + 31u) & ~31u) * (K >> 1)) + ulong(row_g >> 5) * (K >> 6) * 32u + (row_g & 31u)),
          half_flag(hf) {}
    void load(uint b32, uint, thread half out[16]) const {
        uint g = b32 >> 1;
        deq16_q4a_h(wq_s[ulong(g) * 128u + (b32 & 1u) * 2u], wd_s[ulong(g) * 32u], out);
    }
};

struct LoaderQ4K {
    device const block_q4_K *wr;
    LoaderQ4K(device const uchar *W, uint, uint K, uint row_g, uint)
        : wr((device const block_q4_K *)W + ulong(row_g) * (K >> 8)) {}
    void load(uint b32, uint h_w, thread half out[16]) const {
        deq16_q4_k_h(wr[b32 >> 3], b32 & 7u, h_w, out);
    }
};

struct LoaderQ6K {
    device const block_q6_K *wr;
    LoaderQ6K(device const uchar *W, uint, uint K, uint row_g, uint)
        : wr((device const block_q6_K *)W + ulong(row_g) * (K >> 8)) {}
    void load(uint b32, uint h_w, thread half out[16]) const {
        deq16_q6_k_h(wr[b32 >> 3], b32 & 7u, h_w, out);
    }
};

struct LoaderQ8 {
    device const block_q8_0 *wr;
    LoaderQ8(device const uchar *W, uint, uint K, uint row_g, uint)
        : wr((device const block_q8_0 *)W + ulong(row_g) * (K >> 5)) {}
    void load(uint b32, uint h_w, thread half out[16]) const {
        deq16_q8_h(wr[b32], h_w, out);
    }
};

kernel void mcpo_embed_lookup(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w [[buffer(1)]],
    device const int *toks [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint dim = cfg[0];
    uint gtype = cfg[1];
    uint row_bytes = cfg[2];
    uint tok_idx = tgpig.y;
    int tid_val = toks[tok_idx];
    uint d_base = tgpig.x * 256u;
    if (d_base >= dim) return;
    device const uchar *src = w + ulong(tid_val) * row_bytes;
    device float *dst = out + ulong(tok_idx) * dim;

    if (gtype == 0u) {
        device const float *sf = (device const float *)src;
        if (d_base + tid < dim) dst[d_base + tid] = sf[d_base + tid];
    } else if (gtype == 1u) {
        device const half *sh = (device const half *)src;
        if (d_base + tid < dim) dst[d_base + tid] = float(sh[d_base + tid]);
    } else if (gtype == 30u) {
        device const bfloat *sb = (device const bfloat *)src;
        if (d_base + tid < dim) dst[d_base + tid] = float(sb[d_base + tid]);
    } else if (gtype == 8u) {
        uint elem = d_base + tid;
        if (elem < dim) {
            device const block_q8_0 *blks = (device const block_q8_0 *)src;
            dst[elem] = float(blks[elem >> 5].d) * float(blks[elem >> 5].qs[elem & 31u]);
        }
    } else if (gtype == 2u) {
        uint elem = d_base + tid;
        if (elem < dim) {
            device const block_q4_0 *blks = (device const block_q4_0 *)src;
            uint b = elem >> 5;
            uint r = elem & 31u;
            uchar byte_v = blks[b].qs[r & 15u];
            int q = (r < 16u) ? int(byte_v & 0x0Fu) - 8 : int(byte_v >> 4) - 8;
            dst[elem] = float(blks[b].d) * float(q);
        }
    } else if (gtype == 12u) {
        device const block_q4_K *blks = (device const block_q4_K *)src;
        uint b = d_base >> 8;
        device const block_q4_K &blk = blks[b];
        uint j = tid >> 6;
        uint sub = tid & 63u;
        float d1, m1;
        k4_scale_min(j * 2u + (sub >> 5), blk.scales, d1, m1, float(blk.d), float(blk.dmin));
        uchar bv = blk.qs[j * 32u + (sub & 31u)];
        uchar q = (sub < 32u) ? (bv & 0x0Fu) : (bv >> 4);
        dst[d_base + tid] = d1 * float(q) - m1;
    } else if (gtype == 14u) {
        device const block_q6_K *blks = (device const block_q6_K *)src;
        uint b = d_base >> 8;
        device const block_q6_K &blk = blks[b];
        uint half_idx = tid >> 7;
        uint rem = tid & 127u;
        uint quad = rem >> 5;
        uint l = rem & 31u;
        device const uchar *ql = blk.ql + half_idx * 64u;
        device const uchar *qh = blk.qh + half_idx * 32u;
        device const char *sc = blk.scales + half_idx * 8u;
        uint is = l >> 4;
        uchar qlow = (quad == 0u) ? (ql[l] & 0x0Fu) :
                     (quad == 1u) ? (ql[l + 32u] & 0x0Fu) :
                     (quad == 2u) ? (ql[l] >> 4) : (ql[l + 32u] >> 4);
        uchar qhi = (qh[l] >> (quad * 2u)) & 3u;
        int q = int(qlow | (qhi << 4)) - 32;
        dst[d_base + tid] = float(blk.d) * float(sc[is + quad * 2u]) * float(q);
    }
}

kernel void mcpo_rmsnorm(
    constant uint *cfg [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    float eps = as_type<float>(cfg[1]);
    device const float4 *x4 = (device const float4 *)(x + ulong(row) * dim);
    device const float4 *w4 = (device const float4 *)w;
    device float4 *o4 = (device float4 *)(out + ulong(row) * dim);
    uint n4 = dim >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 128u) {
        float4 v = x4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float ps[4];
    if (lane == 0u) ps[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((ps[0] + ps[1]) + (ps[2] + ps[3])) / float(dim) + eps);
    for (uint i = tid; i < n4; i += 128u) {
        o4[i] = x4[i] * inv * w4[i];
    }
}

kernel void mcpo_add_f32(
    constant uint *cfg [[buffer(0)]],
    device float *dst [[buffer(1)]],
    device const float *src [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint n = cfg[0];
    if (tid < n) dst[tid] += src[tid];
}

static inline float gdn_inv_rms32(device const float *gdn_rms, uint head, float eps) {
    device const float4 *p = (device const float4 *)(gdn_rms + ulong(head) * 32u);
    float4 s = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    return rsqrt(((s.x + s.y) + (s.z + s.w)) / 128.0f + eps);
}

kernel void mcpo_ssm_out_q4a_nt1(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    device const float *gdn_rms [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint r0 = (tg_id * 2u + sg) * 4u;
    uint hv = K >> 7;
    threadgroup float inv_h[64];
    if (sg == 0u && lane < hv) inv_h[lane] = gdn_inv_rms32(gdn_rms, lane, eps);
    if (sg == 1u && (lane + 32u) < hv) inv_h[lane + 32u] = gdn_inv_rms32(gdn_rms, lane + 32u, eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N, ok2 = (r0 + 2u) < N, ok3 = (r0 + 3u) < N;
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint s = r0 >> 5, lr = r0 & 31u;
    device const uint2 *wq_s = (device const uint2 *)W + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)X;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < nb16; b += 32u) {
        uint xi4 = b << 2;
        float inv = inv_h[b >> 3];
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        float xsum = (((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w))) * inv;
        float4 sci = sc * inv;
        v0 *= sci; v1 *= sci; v2 *= sci; v3 *= sci;
        uint g = b >> 2, sub = b & 3u;
        device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
        device const half2 *dg = wd_s + ulong(g) * 32u;
        half4 d01 = *(device const half4 *)(dg);
        half4 d23 = *(device const half4 *)(dg + 2u);
        a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
        a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
        a2 += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
        a3 += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
            if (ok2) Y[r0 + 2u] += a2;
            if (ok3) Y[r0 + 3u] += a3;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
            if (ok2) Y[r0 + 2u] = a2;
            if (ok3) Y[r0 + 3u] = a3;
        }
    }
}

template <uint RSG>
kernel void mcpo_ssm_out_q4a_nt1_sk4_t(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    device const float *gdn_rms [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint r0 = tg_id * RSG;
    if (r0 >= N) return;
    uint tid = sg * 32u + lane;
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint s = r0 >> 5, lr = r0 & 31u;
    device const uint2 *wq_s = (device const uint2 *)W + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)X;
    device const float4 *rms4 = (device const float4 *)gdn_rms;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float a[RSG];
    #pragma unroll
    for (uint r = 0u; r < RSG; ++r) a[r] = 0.0f;
    for (uint b = tid; b < nb16; b += 128u) {
        uint xi4 = b << 2;
        uint head = b >> 3;
        float4 rv = rms4[head * 8u + (lane & 7u)];
        float ss = (rv.x + rv.y) + (rv.z + rv.w);
        ss += simd_shuffle_xor(ss, 1u);
        ss += simd_shuffle_xor(ss, 2u);
        ss += simd_shuffle_xor(ss, 4u);
        float inv = rsqrt(ss / 128.0f + eps);
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        float xsum = (((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w))) * inv;
        float4 sci = sc * inv;
        v0 *= sci; v1 *= sci; v2 *= sci; v3 *= sci;
        uint g = b >> 2, sub = b & 3u;
        device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
        device const half2 *dg = wd_s + ulong(g) * 32u;
        half4 d01 = *(device const half4 *)(dg);
        a[0] += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
        a[1] += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
        if (RSG == 4u) {
            half4 d23 = *(device const half4 *)(dg + 2u);
            a[2] += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
            a[3] += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
        }
    }
    threadgroup float red[4][4];
    #pragma unroll
    for (uint r = 0u; r < RSG; ++r) {
        float v = simd_sum(a[r]);
        if (lane == 0u) red[sg][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < RSG && (r0 + lane) < N) {
        float tot = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        if (add_res) Y[r0 + lane] += tot;
        else Y[r0 + lane] = tot;
    }
}
template [[host_name("mcpo_ssm_out_q4a_nt1_4r_sk4")]] kernel void mcpo_ssm_out_q4a_nt1_sk4_t<4u>(constant uint*, device const uchar*, device const float*, device float*, device const float*, uint, ushort, ushort);
template [[host_name("mcpo_ssm_out_q4a_nt1_2r_sk4")]] kernel void mcpo_ssm_out_q4a_nt1_sk4_t<2u>(constant uint*, device const uchar*, device const float*, device float*, device const float*, uint, ushort, ushort);

template <uint RSG>
kernel void mcpo_gemv_q4a_nt1_sk4_t(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint r0 = tg_id * RSG;
    if (r0 >= N) return;
    uint tid = sg * 32u + lane;
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint s = r0 >> 5, lr = r0 & 31u;
    device const uint2 *wq_s = (device const uint2 *)W + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)X;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float a[RSG];
    #pragma unroll
    for (uint r = 0u; r < RSG; ++r) a[r] = 0.0f;
    for (uint b = tid; b < nb16; b += 128u) {
        uint xi4 = b << 2;
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        uint g = b >> 2, sub = b & 3u;
        device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
        device const half2 *dg = wd_s + ulong(g) * 32u;
        half4 d01 = *(device const half4 *)(dg);
        a[0] += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
        a[1] += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
        if (RSG == 4u) {
            half4 d23 = *(device const half4 *)(dg + 2u);
            a[2] += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
            a[3] += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
        }
    }
    threadgroup float red[4][4];
    #pragma unroll
    for (uint r = 0u; r < RSG; ++r) {
        float v = simd_sum(a[r]);
        if (lane == 0u) red[sg][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < RSG && (r0 + lane) < N) {
        float tot = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        if (add_res) Y[r0 + lane] += tot;
        else Y[r0 + lane] = tot;
    }
}
template [[host_name("mcpo_gemv_q4a_nt1_4r_sk4")]] kernel void mcpo_gemv_q4a_nt1_sk4_t<4u>(constant uint*, device const uchar*, device const float*, device float*, uint, ushort, ushort);
template [[host_name("mcpo_gemv_q4a_nt1_2r_sk4")]] kernel void mcpo_gemv_q4a_nt1_sk4_t<2u>(constant uint*, device const uchar*, device const float*, device float*, uint, ushort, ushort);

kernel void mcpo_ssm_out_q4_k_nt1(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    device const float *gdn_rms [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint r0 = (tg_id * 2u + sg) * 2u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    uint nb = K >> 8;
    device const block_q4_K *w0 = W + ulong(r0) * nb;
    device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;
    device const float4 *rms4 = (device const float4 *)gdn_rms;
    uint ib = lane >> 3;
    uint j = (lane >> 1) & 3u;
    uint l = (lane & 1u) * 16u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib; b < nb; b += 4u) {
        uint head = (b << 1) | ((lane >> 2) & 1u);
        uint ri = head * 8u + (lane & 3u) * 2u;
        float4 rs = rms4[ri] + rms4[ri + 1u];
        float ss = (rs.x + rs.y) + (rs.z + rs.w);
        ss += simd_shuffle_xor(ss, 1u);
        ss += simd_shuffle_xor(ss, 2u);
        float inv = rsqrt(ss / 128.0f + eps);
        device const float *xt = X + b * 256u + j * 64u + l;
        uint4 qa = *(device const uint4 *)(w0[b].qs + j * 32u + l);
        uint4 qb = *(device const uint4 *)(w1[b].qs + j * 32u + l);
        float s0 = 0.0f, s1 = 0.0f;
        float d0_0 = 0.0f, d1_0 = 0.0f, d0_1 = 0.0f, d1_1 = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 x0 = *(device const float4 *)(xt + c * 4u);
            float4 x1 = *(device const float4 *)(xt + 32u + c * 4u);
            s0 += (x0.x + x0.y) + (x0.z + x0.w);
            s1 += (x1.x + x1.y) + (x1.z + x1.w);
            uchar4 q0 = as_type<uchar4>(qa[c]);
            d0_0 += dot(float4(q0 & 0x0Fu), x0);
            d1_0 += dot(float4(q0 >> 4), x1);
            if (ok1) {
                uchar4 q1 = as_type<uchar4>(qb[c]);
                d0_1 += dot(float4(q1 & 0x0Fu), x0);
                d1_1 += dot(float4(q1 >> 4), x1);
            }
        }
        float d1, m1, d2, m2;
        q4_k_scales(w0[b], j, d1, m1, d2, m2);
        a0 = fma(fma(d1, d0_0, fma(-m1, s0, fma(d2, d1_0, -m2 * s1))), inv, a0);
        if (ok1) {
            q4_k_scales(w1[b], j, d1, m1, d2, m2);
            a1 = fma(fma(d1, d0_1, fma(-m1, s0, fma(d2, d1_1, -m2 * s1))), inv, a1);
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
        }
    }
}

kernel void mcpo_ssm_out_q6_k_nt1(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    device const float *gdn_rms [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint hv = K >> 7;
    threadgroup float inv_h[64];
    if (sg == 0u && lane < hv) inv_h[lane] = gdn_inv_rms32(gdn_rms, lane, eps);
    if (sg == 1u && (lane + 32u) < hv) inv_h[lane + 32u] = gdn_inv_rms32(gdn_rms, lane + 32u, eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nb = K >> 8;
    uint r0 = (tg_id * 2u + sg) * 4u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N, ok2 = (r0 + 2u) < N, ok3 = (r0 + 3u) < N;
    device const block_q6_K *w0 = W + ulong(r0) * nb;
    device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
    device const block_q6_K *w2 = ok2 ? (w0 + 2u * nb) : w0;
    device const block_q6_K *w3 = ok3 ? (w0 + 3u * nb) : w0;
    uint half_idx = lane >> 4;
    uint l = (lane & 15u) * 2u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        float inv = inv_h[b * 2u + half_idx];
        device const float *xt = X + b * 256u + half_idx * 128u + l;
        float2 x0 = *(device const float2 *)(xt) * inv;
        float2 x1 = *(device const float2 *)(xt + 32u) * inv;
        float2 x2 = *(device const float2 *)(xt + 64u) * inv;
        float2 x3 = *(device const float2 *)(xt + 96u) * inv;
        float m0 = -32.0f * (x0.x + x0.y);
        float m1 = -32.0f * (x1.x + x1.y);
        float m2 = -32.0f * (x2.x + x2.y);
        float m3 = -32.0f * (x3.x + x3.y);
        a0 += q6_k_lane8_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a1 += q6_k_lane8_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a2 += q6_k_lane8_dot_s(w2[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a3 += q6_k_lane8_dot_s(w3[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
            if (ok2) Y[r0 + 2u] += a2;
            if (ok3) Y[r0 + 3u] += a3;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
            if (ok2) Y[r0 + 2u] = a2;
            if (ok3) Y[r0 + 3u] = a3;
        }
    }
}

kernel void mcpo_gemv_q4a_nt1(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint r0 = (tg_id * 2u + sg) * 4u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N, ok2 = (r0 + 2u) < N, ok3 = (r0 + 3u) < N;
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint s = r0 >> 5, lr = r0 & 31u;
    device const uint2 *wq_s = (device const uint2 *)W + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)X;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < nb16; b += 32u) {
        uint xi4 = b << 2;
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        uint g = b >> 2, sub = b & 3u;
        device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
        device const half2 *dg = wd_s + ulong(g) * 32u;
        half4 d01 = *(device const half4 *)(dg);
        half4 d23 = *(device const half4 *)(dg + 2u);
        a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
        a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
        a2 += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
        a3 += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
            if (ok2) Y[r0 + 2u] += a2;
            if (ok3) Y[r0 + 3u] += a3;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
            if (ok2) Y[r0 + 2u] = a2;
            if (ok3) Y[r0 + 3u] = a3;
        }
    }
}

static inline void q4a_nt1_rms_4r(
    device const uchar *W, uint N, uint K,
    device const float *X, device const float *Wn, device float *Y,
    uint r0, float eps, ushort lane)
{
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N, ok2 = (r0 + 2u) < N, ok3 = (r0 + 3u) < N;
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint s = r0 >> 5, lr = r0 & 31u;
    device const uint2 *wq_s = (device const uint2 *)W + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)X;
    device const float4 *wn4 = (device const float4 *)Wn;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float ss = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < nb16; b += 32u) {
        uint xi4 = b << 2;
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        ss += (dot(v0, v0) + dot(v1, v1)) + (dot(v2, v2) + dot(v3, v3));
        v0 *= wn4[xi4]; v1 *= wn4[xi4 + 1u]; v2 *= wn4[xi4 + 2u]; v3 *= wn4[xi4 + 3u];
        float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        uint g = b >> 2, sub = b & 3u;
        device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
        device const half2 *dg = wd_s + ulong(g) * 32u;
        half4 d01 = *(device const half4 *)(dg);
        half4 d23 = *(device const half4 *)(dg + 2u);
        a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
        a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
        a2 += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
        a3 += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
    }
    float inv = rsqrt(simd_sum(ss) / float(K) + eps);
    a0 = simd_sum(a0) * inv; a1 = simd_sum(a1) * inv; a2 = simd_sum(a2) * inv; a3 = simd_sum(a3) * inv;
    if (lane == 0u) {
        Y[r0] = a0;
        if (ok1) Y[r0 + 1u] = a1;
        if (ok2) Y[r0 + 2u] = a2;
        if (ok3) Y[r0 + 3u] = a3;
    }
}

kernel void mcpo_gdn_in_proj_q4a_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_qkv [[buffer(1)]],
    device const uchar *w_gate [[buffer(2)]],
    device const half *w_ba [[buffer(3)]],
    device const float *X [[buffer(4)]],
    device const float *Wn [[buffer(5)]],
    device const float *ssm_a [[buffer(6)]],
    device const float *ssm_dt [[buffer(7)]],
    device float *y_qkv [[buffer(8)]],
    device float *y_z [[buffer(9)]],
    device float *bg_out [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint qkv_dim = cfg[0];
    uint v_dim = cfg[1];
    uint hv = cfg[2];
    uint dim = cfg[3];
    float eps = as_type<float>(cfg[4]);
    uint ntg_ba = (hv + 1u) >> 1;
    uint ntg_qkv = (qkv_dim + 7u) >> 3;
    if (tg_id < ntg_ba) {
        uint h = tg_id * 2u + sg;
        if (h >= hv) return;
        uint d4 = dim >> 2;
        device const half4 *wa = (device const half4 *)(w_ba + ulong(h) * dim);
        device const half4 *wb = (device const half4 *)(w_ba + ulong(hv + h) * dim);
        device const float4 *x4 = (device const float4 *)X;
        device const float4 *wn4 = (device const float4 *)Wn;
        float ss = 0.0f, aa = 0.0f, ab = 0.0f;
        for (uint i = lane; i < d4; i += 32u) {
            float4 xv = x4[i];
            ss += dot(xv, xv);
            xv *= wn4[i];
            aa += dot(float4(wa[i]), xv);
            ab += dot(float4(wb[i]), xv);
        }
        float inv = rsqrt(simd_sum(ss) / float(dim) + eps);
        aa = simd_sum(aa) * inv;
        ab = simd_sum(ab) * inv;
        if (lane == 0u) {
            float b = sigmoid_f(ab);
            float av = aa + ssm_dt[h];
            float sp = av > 20.0f ? av : log(1.0f + exp(av));
            bg_out[h] = b;
            bg_out[hv + h] = ssm_a[h] * sp;
        }
    } else {
        uint lt0 = tg_id - ntg_ba;
        bool is_qkv = (lt0 < ntg_qkv);
        device const uchar *W = is_qkv ? w_qkv : w_gate;
        uint N = is_qkv ? qkv_dim : v_dim;
        device float *Y = is_qkv ? y_qkv : y_z;
        uint lt = is_qkv ? lt0 : (lt0 - ntg_qkv);
        q4a_nt1_rms_4r(W, N, dim, X, Wn, Y, (lt * 2u + sg) * 4u, eps, lane);
    }
}

kernel void mcpo_gqa_qkv_q4a_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_q [[buffer(1)]],
    device const uchar *w_k [[buffer(2)]],
    device const uchar *w_v [[buffer(3)]],
    device const float *X [[buffer(4)]],
    device const float *Wn [[buffer(5)]],
    device float *y_q [[buffer(6)]],
    device float *y_k [[buffer(7)]],
    device float *y_v [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint full_q_dim = cfg[0];
    uint kv_dim = cfg[1];
    uint dim = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint ntg_q = (full_q_dim + 7u) >> 3;
    uint ntg_k = (kv_dim + 7u) >> 3;
    device const uchar *W;
    uint N;
    device float *Y;
    uint lt;
    if (tg_id < ntg_q) {
        W = w_q; N = full_q_dim; Y = y_q; lt = tg_id;
    } else if (tg_id < ntg_q + ntg_k) {
        W = w_k; N = kv_dim; Y = y_k; lt = tg_id - ntg_q;
    } else {
        W = w_v; N = kv_dim; Y = y_v; lt = tg_id - ntg_q - ntg_k;
    }
    q4a_nt1_rms_4r(W, N, dim, X, Wn, Y, (lt * 2u + sg) * 4u, eps, lane);
}

static inline void q4k_nt1_rms_2r(
    device const block_q4_K *W, uint N, uint K,
    device const float *X, device const float *Wn, device float *Y,
    uint r0, float eps, ushort lane)
{
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    uint nb = K >> 8;
    device const block_q4_K *w0 = W + ulong(r0) * nb;
    device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;
    uint ib = lane >> 3;
    uint j = (lane >> 1) & 3u;
    uint l = (lane & 1u) * 16u;
    float ss = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib; b < nb; b += 4u) {
        uint off = b * 256u + j * 64u + l;
        device const float *xt = X + off;
        device const float *wt = Wn + off;
        uint4 qa = *(device const uint4 *)(w0[b].qs + j * 32u + l);
        uint4 qb = *(device const uint4 *)(w1[b].qs + j * 32u + l);
        float s0 = 0.0f, s1 = 0.0f;
        float d0_0 = 0.0f, d1_0 = 0.0f, d0_1 = 0.0f, d1_1 = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 x0 = *(device const float4 *)(xt + c * 4u);
            float4 x1 = *(device const float4 *)(xt + 32u + c * 4u);
            ss += dot(x0, x0) + dot(x1, x1);
            x0 *= *(device const float4 *)(wt + c * 4u);
            x1 *= *(device const float4 *)(wt + 32u + c * 4u);
            s0 += (x0.x + x0.y) + (x0.z + x0.w);
            s1 += (x1.x + x1.y) + (x1.z + x1.w);
            uchar4 q0 = as_type<uchar4>(qa[c]);
            d0_0 += dot(float4(q0 & 0x0Fu), x0);
            d1_0 += dot(float4(q0 >> 4), x1);
            if (ok1) {
                uchar4 q1 = as_type<uchar4>(qb[c]);
                d0_1 += dot(float4(q1 & 0x0Fu), x0);
                d1_1 += dot(float4(q1 >> 4), x1);
            }
        }
        float d1, m1, d2, m2;
        q4_k_scales(w0[b], j, d1, m1, d2, m2);
        a0 += fma(d1, d0_0, fma(-m1, s0, fma(d2, d1_0, -m2 * s1)));
        if (ok1) {
            q4_k_scales(w1[b], j, d1, m1, d2, m2);
            a1 += fma(d1, d0_1, fma(-m1, s0, fma(d2, d1_1, -m2 * s1)));
        }
    }
    float inv = rsqrt(simd_sum(ss) / float(K) + eps);
    a0 = simd_sum(a0) * inv;
    a1 = simd_sum(a1) * inv;
    if (lane == 0u) {
        Y[r0] = a0;
        if (ok1) Y[r0 + 1u] = a1;
    }
}

static inline void q6k_nt1_rms_2r(
    device const block_q6_K *W, uint N, uint K,
    device const float *X, device const float *Wn, device float *Y,
    uint r0, float eps, ushort lane)
{
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    uint nb = K >> 8;
    device const block_q6_K *w0 = W + ulong(r0) * nb;
    device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
    uint ib = lane >> 4;
    uint half_idx = (lane >> 3) & 1u;
    uint l = (lane & 7u) * 4u;
    float ss = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib; b < nb; b += 2u) {
        uint off = b * 256u + half_idx * 128u + l;
        device const float *xt = X + off;
        device const float *wt = Wn + off;
        float4 x0 = *(device const float4 *)(xt);
        float4 x1 = *(device const float4 *)(xt + 32u);
        float4 x2 = *(device const float4 *)(xt + 64u);
        float4 x3 = *(device const float4 *)(xt + 96u);
        ss += (dot(x0, x0) + dot(x1, x1)) + (dot(x2, x2) + dot(x3, x3));
        x0 *= *(device const float4 *)(wt);
        x1 *= *(device const float4 *)(wt + 32u);
        x2 *= *(device const float4 *)(wt + 64u);
        x3 *= *(device const float4 *)(wt + 96u);
        float m0 = -32.0f * ((x0.x + x0.y) + (x0.z + x0.w));
        float m1 = -32.0f * ((x1.x + x1.y) + (x1.z + x1.w));
        float m2 = -32.0f * ((x2.x + x2.y) + (x2.z + x2.w));
        float m3 = -32.0f * ((x3.x + x3.y) + (x3.z + x3.w));
        a0 += q6_k_lane16_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        if (ok1) a1 += q6_k_lane16_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
    }
    float inv = rsqrt(simd_sum(ss) / float(K) + eps);
    a0 = simd_sum(a0) * inv;
    a1 = simd_sum(a1) * inv;
    if (lane == 0u) {
        Y[r0] = a0;
        if (ok1) Y[r0 + 1u] = a1;
    }
}

template <bool QKV_Q6K>
kernel void mcpo_gdn_in_proj_qk_nt1_rms_t(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_qkv [[buffer(1)]],
    device const block_q4_K *w_gate [[buffer(2)]],
    device const half *w_ba [[buffer(3)]],
    device const float *X [[buffer(4)]],
    device const float *Wn [[buffer(5)]],
    device const float *ssm_a [[buffer(6)]],
    device const float *ssm_dt [[buffer(7)]],
    device float *y_qkv [[buffer(8)]],
    device float *y_z [[buffer(9)]],
    device float *bg_out [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint qkv_dim = cfg[0];
    uint v_dim = cfg[1];
    uint hv = cfg[2];
    uint dim = cfg[3];
    float eps = as_type<float>(cfg[4]);
    uint ntg_ba = (hv + 3u) >> 2;
    uint ntg_qkv = (qkv_dim + 7u) >> 3;
    if (tg_id < ntg_ba) {
        uint h = tg_id * 4u + sg;
        if (h >= hv) return;
        uint d4 = dim >> 2;
        device const half4 *wa = (device const half4 *)(w_ba + ulong(h) * dim);
        device const half4 *wb = (device const half4 *)(w_ba + ulong(hv + h) * dim);
        device const float4 *x4 = (device const float4 *)X;
        device const float4 *wn4 = (device const float4 *)Wn;
        float ss = 0.0f, aa = 0.0f, ab = 0.0f;
        for (uint i = lane; i < d4; i += 32u) {
            float4 xv = x4[i];
            ss += dot(xv, xv);
            xv *= wn4[i];
            aa += dot(float4(wa[i]), xv);
            ab += dot(float4(wb[i]), xv);
        }
        float inv = rsqrt(simd_sum(ss) / float(dim) + eps);
        aa = simd_sum(aa) * inv;
        ab = simd_sum(ab) * inv;
        if (lane == 0u) {
            float b = sigmoid_f(ab);
            float av = aa + ssm_dt[h];
            float sp = av > 20.0f ? av : log(1.0f + exp(av));
            bg_out[h] = b;
            bg_out[hv + h] = ssm_a[h] * sp;
        }
    } else if (tg_id < ntg_ba + ntg_qkv) {
        uint lt = tg_id - ntg_ba;
        uint r0 = (lt * 4u + sg) * 2u;
        if (QKV_Q6K) {
            q6k_nt1_rms_2r((device const block_q6_K *)w_qkv, qkv_dim, dim, X, Wn, y_qkv, r0, eps, lane);
        } else {
            q4k_nt1_rms_2r((device const block_q4_K *)w_qkv, qkv_dim, dim, X, Wn, y_qkv, r0, eps, lane);
        }
    } else {
        uint lt = tg_id - ntg_ba - ntg_qkv;
        uint r0 = (lt * 4u + sg) * 2u;
        q4k_nt1_rms_2r(w_gate, v_dim, dim, X, Wn, y_z, r0, eps, lane);
    }
}
template [[host_name("mcpo_gdn_in_proj_q4k_nt1_rms")]] kernel void mcpo_gdn_in_proj_qk_nt1_rms_t<false>(constant uint*, device const uchar*, device const block_q4_K*, device const half*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, uint, ushort, ushort);
template [[host_name("mcpo_gdn_in_proj_q6k_q4k_nt1_rms")]] kernel void mcpo_gdn_in_proj_qk_nt1_rms_t<true>(constant uint*, device const uchar*, device const block_q4_K*, device const half*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, uint, ushort, ushort);

template <bool V_Q6K>
kernel void mcpo_gqa_qkv_qk_nt1_rms_t(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_q [[buffer(1)]],
    device const block_q4_K *w_k [[buffer(2)]],
    device const uchar *w_v [[buffer(3)]],
    device const float *X [[buffer(4)]],
    device const float *Wn [[buffer(5)]],
    device float *y_q [[buffer(6)]],
    device float *y_k [[buffer(7)]],
    device float *y_v [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint full_q_dim = cfg[0];
    uint kv_dim = cfg[1];
    uint dim = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint ntg_q = (full_q_dim + 7u) >> 3;
    uint ntg_k = (kv_dim + 7u) >> 3;
    if (tg_id < ntg_q) {
        q4k_nt1_rms_2r(w_q, full_q_dim, dim, X, Wn, y_q, (tg_id * 4u + sg) * 2u, eps, lane);
    } else if (tg_id < ntg_q + ntg_k) {
        uint lt = tg_id - ntg_q;
        q4k_nt1_rms_2r(w_k, kv_dim, dim, X, Wn, y_k, (lt * 4u + sg) * 2u, eps, lane);
    } else {
        uint lt = tg_id - ntg_q - ntg_k;
        uint r0 = (lt * 4u + sg) * 2u;
        if (V_Q6K) {
            q6k_nt1_rms_2r((device const block_q6_K *)w_v, kv_dim, dim, X, Wn, y_v, r0, eps, lane);
        } else {
            q4k_nt1_rms_2r((device const block_q4_K *)w_v, kv_dim, dim, X, Wn, y_v, r0, eps, lane);
        }
    }
}
template [[host_name("mcpo_gqa_qkv_q4k_nt1_rms")]] kernel void mcpo_gqa_qkv_qk_nt1_rms_t<false>(constant uint*, device const block_q4_K*, device const block_q4_K*, device const uchar*, device const float*, device const float*, device float*, device float*, device float*, uint, ushort, ushort);
template [[host_name("mcpo_gqa_qkv_q4k_q6k_nt1_rms")]] kernel void mcpo_gqa_qkv_qk_nt1_rms_t<true>(constant uint*, device const block_q4_K*, device const block_q4_K*, device const uchar*, device const float*, device const float*, device float*, device float*, device float*, uint, ushort, ushort);

kernel void mcpo_gemv_q4a_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint r0 = (tg_id * 2u + sg) * 4u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N, ok2 = (r0 + 2u) < N, ok3 = (r0 + 3u) < N;
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint s = r0 >> 5, lr = r0 & 31u;
    device const uint2 *wq_s = (device const uint2 *)W + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)X;
    device const float4 *wn4 = (device const float4 *)Wn;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float ss = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < nb16; b += 32u) {
        uint xi4 = b << 2;
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        ss += (dot(v0, v0) + dot(v1, v1)) + (dot(v2, v2) + dot(v3, v3));
        v0 *= wn4[xi4]; v1 *= wn4[xi4 + 1u]; v2 *= wn4[xi4 + 2u]; v3 *= wn4[xi4 + 3u];
        float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        uint g = b >> 2, sub = b & 3u;
        device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
        device const half2 *dg = wd_s + ulong(g) * 32u;
        half4 d01 = *(device const half4 *)(dg);
        half4 d23 = *(device const half4 *)(dg + 2u);
        a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
        a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
        a2 += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
        a3 += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
    }
    float inv = rsqrt(simd_sum(ss) / float(K) + eps);
    a0 = simd_sum(a0) * inv; a1 = simd_sum(a1) * inv; a2 = simd_sum(a2) * inv; a3 = simd_sum(a3) * inv;
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
            if (ok2) Y[r0 + 2u] += a2;
            if (ok3) Y[r0 + 3u] += a3;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
            if (ok2) Y[r0 + 2u] = a2;
            if (ok3) Y[r0 + 3u] = a3;
        }
    }
}

static inline void mcpo_q4a_fill_as_k128(
    device const float *x_base, uint k_stride, uint nt, uint k0, uint tid, uint n_threads,
    threadgroup half *As)
{
    for (uint idx = tid; idx < 256u; idx += n_threads) {
        uint r = idx >> 5u;
        uint q4 = idx & 31u;
        half4 v = (r < nt)
            ? half4(*(device const float4 *)(x_base + ulong(r) * k_stride + k0 + (q4 << 2)))
            : half4(0.0h);
        uint c = q4 >> 3u;
        uint j0 = (q4 & 7u) << 1;
        uint k_lo = c << 1, k_hi = k_lo + 1u;
        As[(j0 * 8u + k_lo) * 8u + r] = v.x;
        As[(j0 * 8u + k_hi) * 8u + r] = v.y;
        As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
        As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
    }
}

kernel void mcpo_mm_q4a_nt8(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0], K = cfg[1], add_res = cfg[2], M = cfg[3];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, M - t_base);
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    uint c = fc >> 1;
    uint r_base = (tgpig.x * 4u + sg) * 16u;
    uint s = r_base >> 5;
    uint lr0 = (r_base & 31u) + fr;
    uint lr1 = lr0 + 8u;
    bool valid_s = r_base < n_pad;
    ulong s_q = valid_s ? (ulong(s) * ng * 64u) : 0ul;
    ulong s_d = valid_s ? (ulong(s) * ng * 32u) : 0ul;
    device const uint4 *wq_s = (device const uint4 *)W + s_q;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + s_d;
    device const float *xb = X + ulong(t_base) * K;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 1024];
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        mcpo_q4a_fill_as_k128(xb, K, nt, k0, tid, 128u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint g = bi >> 1, h32 = bi & 1u;
        uint4 q0 = wq_s[ulong(g) * 64u + lr0 * 2u + h32];
        uint4 q1 = wq_s[ulong(g) * 64u + lr1 * 2u + h32];
        half2 dm0 = wd_s[ulong(g) * 32u + lr0];
        half2 dm1 = wd_s[ulong(g) * 32u + lr1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0, W1;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint widx = j >> 2, shf = (j & 3u) << 3;
            half2 w0 = q4a_deq2_h2((q0[widx] >> shf) & 0xFFu, s0, m0);
            half2 w1 = q4a_deq2_h2((q1[widx] >> shf) & 0xFFu, s1, m1);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
            simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
        }
        buf ^= 1u;
    }
    uint row0 = r_base + fr, row1 = r_base + 8u + fr;
    if (row0 < N) {
        if (add_res) {
            if (fc < nt) Y[ulong(t_base + fc) * N + row0] += mc0.thread_elements()[0];
            if (fc + 1u < nt) Y[ulong(t_base + fc + 1u) * N + row0] += mc0.thread_elements()[1];
        } else {
            if (fc < nt) Y[ulong(t_base + fc) * N + row0] = mc0.thread_elements()[0];
            if (fc + 1u < nt) Y[ulong(t_base + fc + 1u) * N + row0] = mc0.thread_elements()[1];
        }
    }
    if (row1 < N) {
        if (add_res) {
            if (fc < nt) Y[ulong(t_base + fc) * N + row1] += mc1.thread_elements()[0];
            if (fc + 1u < nt) Y[ulong(t_base + fc + 1u) * N + row1] += mc1.thread_elements()[1];
        } else {
            if (fc < nt) Y[ulong(t_base + fc) * N + row1] = mc1.thread_elements()[0];
            if (fc + 1u < nt) Y[ulong(t_base + fc + 1u) * N + row1] = mc1.thread_elements()[1];
        }
    }
}

kernel void mcpo_mm_q4a_nt8_32r(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0], K = cfg[1], add_res = cfg[2], M = cfg[3];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, M - t_base);
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    uint c = fc >> 1;
    uint rg = sg >> 1u;
    uint kh = sg & 1u;
    uint r_base = tgpig.x * 32u + rg * 16u;
    uint s = tgpig.x;
    uint lr0 = rg * 16u + fr;
    uint lr1 = lr0 + 8u;
    bool valid_s = r_base < n_pad;
    ulong s_q = valid_s ? (ulong(s) * ng * 64u) : 0ul;
    ulong s_d = valid_s ? (ulong(s) * ng * 32u) : 0ul;
    device const uint4 *wq_s = (device const uint4 *)W + s_q;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + s_d;
    device const float *xb = X + ulong(t_base) * K;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][1024];
    uint sub_tid = rg * 32u + lane;
    uint buf = 0u;
    for (uint k0 = kh * 128u; k0 < K; k0 += 256u) {
        threadgroup half *cur_As = As[buf][kh];
        mcpo_q4a_fill_as_k128(xb, K, nt, k0, sub_tid, 64u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint g = bi >> 1, h32 = bi & 1u;
        uint4 q0 = wq_s[ulong(g) * 64u + lr0 * 2u + h32];
        uint4 q1 = wq_s[ulong(g) * 64u + lr1 * 2u + h32];
        half2 dm0 = wd_s[ulong(g) * 32u + lr0];
        half2 dm1 = wd_s[ulong(g) * 32u + lr1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0, W1;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint widx = j >> 2, shf = (j & 3u) << 3;
            half2 w0 = q4a_deq2_h2((q0[widx] >> shf) & 0xFFu, s0, m0);
            half2 w1 = q4a_deq2_h2((q1[widx] >> shf) & 0xFFu, s1, m1);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
            simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
        }
        buf ^= 1u;
    }
    threadgroup float red[2 * 2 * 128];
    uint bo = (rg * 2u + kh) * 128u + 2u * lane;
    red[bo + 0u] = mc0.thread_elements()[0];
    red[bo + 1u] = mc0.thread_elements()[1];
    red[bo + 64u] = mc1.thread_elements()[0];
    red[bo + 65u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rg_o = tid >> 6u;
    uint sub = tid & 63u;
    ushort l = sub >> 1u;
    ushort e = sub & 1u;
    uint tok = mma_fn(l) + e;
    if (tok < nt) {
        uint r0_o = tgpig.x * 32u + rg_o * 16u + mma_fm(l);
        uint r1_o = r0_o + 8u;
        float s0 = red[(rg_o * 2u + 0u) * 128u + sub] + red[(rg_o * 2u + 1u) * 128u + sub];
        float s1 = red[(rg_o * 2u + 0u) * 128u + 64u + sub] + red[(rg_o * 2u + 1u) * 128u + 64u + sub];
        if (add_res) {
            if (r0_o < N) Y[ulong(t_base + tok) * N + r0_o] += s0;
            if (r1_o < N) Y[ulong(t_base + tok) * N + r1_o] += s1;
        } else {
            if (r0_o < N) Y[ulong(t_base + tok) * N + r0_o] = s0;
            if (r1_o < N) Y[ulong(t_base + tok) * N + r1_o] = s1;
        }
    }
}

template <uint NT>
kernel void mcpo_gemv_q4a_t(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint M = cfg[3];
    uint row = tg_id * 4u + sg;
    if (row >= N) return;
    uint nb = K >> 5;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint k4 = K >> 2;
    uint ib = lane >> 2;
    uint iq = lane & 3u;
    uint s = row >> 5, lr = row & 31u;
    device const uint *wq_s = (device const uint *)W + ulong(s) * ng * 256u + lr * 8u;
    device const half2 *wd_s = (device const half2 *)(W + ulong(n_pad) * (K >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)X;

    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;

    for (uint b = ib; b < nb; b += 8u) {
        uint g = b >> 1;
        uint q = wq_s[ulong(g) * 256u + (b & 1u) * 4u + iq];
        half2 dm = wd_s[ulong(g) * 32u];
        uint xi = (b << 3) + (iq << 1);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            if (t < M) {
                float4 x0 = x4[ulong(t) * k4 + xi];
                float4 x1 = x4[ulong(t) * k4 + xi + 1u];
                acc[t] += q4a_dot8_h(q, x0, x1, dm);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        if (t < M) {
            float s = simd_sum(acc[t]);
            if (lane == 0u) {
                if (add_res) Y[ulong(t) * N + row] += s;
                else Y[ulong(t) * N + row] = s;
            }
        }
    }
}

#define INST_GEMV_Q4A(N) template [[host_name("mcpo_gemv_q4a_nt" #N)]] kernel void mcpo_gemv_q4a_t<N>(constant uint*, device const uchar*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q4A(2)
INST_GEMV_Q4A(4)
INST_GEMV_Q4A(8)

template <uint NT>
kernel void mcpo_gemv_q6_k_t(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint M = cfg[3];
    uint nb = K >> 8;
    uint r0 = (tg_id * 4u + sg) * 2u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    device const block_q6_K *w0 = W + ulong(r0) * nb;
    device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;

    uint half_idx = lane >> 4;
    uint l = (lane & 15u) * 2u;
    float a0[NT];
    float a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint b = 0u; b < nb; ++b) {
        device const block_q6_K &b0 = w0[b];
        device const block_q6_K &b1 = w1[b];
        uint xb = b * 256u + half_idx * 128u + l;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            if (t < M) {
                device const float *xt = X + ulong(t) * K + xb;
                float2 x0 = *(device const float2 *)(xt);
                float2 x1 = *(device const float2 *)(xt + 32u);
                float2 x2 = *(device const float2 *)(xt + 64u);
                float2 x3 = *(device const float2 *)(xt + 96u);
                a0[t] += q6_k_lane8_dot(b0, half_idx, l, x0, x1, x2, x3);
                if (ok1) a1[t] += q6_k_lane8_dot(b1, half_idx, l, x0, x1, x2, x3);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        if (t < M) {
            float s0 = simd_sum(a0[t]);
            float s1 = simd_sum(a1[t]);
            if (lane == 0u) {
                device float *yt = Y + ulong(t) * N;
                if (add_res) {
                    yt[r0] += s0;
                    if (ok1) yt[r0 + 1u] += s1;
                } else {
                    yt[r0] = s0;
                    if (ok1) yt[r0 + 1u] = s1;
                }
            }
        }
    }
}

kernel void mcpo_gemv_q6_k_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint nb = K >> 8;
    uint r0 = (tg_id * 2u + sg) * 4u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N, ok2 = (r0 + 2u) < N, ok3 = (r0 + 3u) < N;
    device const block_q6_K *w0 = W + ulong(r0) * nb;
    device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
    device const block_q6_K *w2 = ok2 ? (w0 + 2u * nb) : w0;
    device const block_q6_K *w3 = ok3 ? (w0 + 3u * nb) : w0;
    uint half_idx = lane >> 4;
    uint l = (lane & 15u) * 2u;
    float ss = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint off = b * 256u + half_idx * 128u + l;
        device const float *xt = X + off;
        device const float *wt = Wn + off;
        float2 x0 = *(device const float2 *)(xt);
        float2 x1 = *(device const float2 *)(xt + 32u);
        float2 x2 = *(device const float2 *)(xt + 64u);
        float2 x3 = *(device const float2 *)(xt + 96u);
        ss += (dot(x0, x0) + dot(x1, x1)) + (dot(x2, x2) + dot(x3, x3));
        x0 *= *(device const float2 *)(wt);
        x1 *= *(device const float2 *)(wt + 32u);
        x2 *= *(device const float2 *)(wt + 64u);
        x3 *= *(device const float2 *)(wt + 96u);
        float m0 = -32.0f * (x0.x + x0.y);
        float m1 = -32.0f * (x1.x + x1.y);
        float m2 = -32.0f * (x2.x + x2.y);
        float m3 = -32.0f * (x3.x + x3.y);
        a0 += q6_k_lane8_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a1 += q6_k_lane8_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a2 += q6_k_lane8_dot_s(w2[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a3 += q6_k_lane8_dot_s(w3[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
    }
    float inv = rsqrt(simd_sum(ss) / float(K) + eps);
    a0 = simd_sum(a0) * inv; a1 = simd_sum(a1) * inv; a2 = simd_sum(a2) * inv; a3 = simd_sum(a3) * inv;
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
            if (ok2) Y[r0 + 2u] += a2;
            if (ok3) Y[r0 + 3u] += a3;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
            if (ok2) Y[r0 + 2u] = a2;
            if (ok3) Y[r0 + 3u] = a3;
        }
    }
}

kernel void mcpo_gemv_q6_k_nt1(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint nb = K >> 8;
    uint r0 = (tg_id * 2u + sg) * 4u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N, ok2 = (r0 + 2u) < N, ok3 = (r0 + 3u) < N;
    device const block_q6_K *w0 = W + ulong(r0) * nb;
    device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
    device const block_q6_K *w2 = ok2 ? (w0 + 2u * nb) : w0;
    device const block_q6_K *w3 = ok3 ? (w0 + 3u * nb) : w0;
    uint half_idx = lane >> 4;
    uint l = (lane & 15u) * 2u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const float *xt = X + b * 256u + half_idx * 128u + l;
        float2 x0 = *(device const float2 *)(xt);
        float2 x1 = *(device const float2 *)(xt + 32u);
        float2 x2 = *(device const float2 *)(xt + 64u);
        float2 x3 = *(device const float2 *)(xt + 96u);
        float m0 = -32.0f * (x0.x + x0.y);
        float m1 = -32.0f * (x1.x + x1.y);
        float m2 = -32.0f * (x2.x + x2.y);
        float m3 = -32.0f * (x3.x + x3.y);
        a0 += q6_k_lane8_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a1 += q6_k_lane8_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a2 += q6_k_lane8_dot_s(w2[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        a3 += q6_k_lane8_dot_s(w3[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
            if (ok2) Y[r0 + 2u] += a2;
            if (ok3) Y[r0 + 3u] += a3;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
            if (ok2) Y[r0 + 2u] = a2;
            if (ok3) Y[r0 + 3u] = a3;
        }
    }
}

#define INST_GEMV_Q6K(N) template [[host_name("mcpo_gemv_q6_k_nt" #N)]] kernel void mcpo_gemv_q6_k_t<N>(constant uint*, device const block_q6_K*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q6K(2)
INST_GEMV_Q6K(4)
INST_GEMV_Q6K(8)

kernel void mcpo_gemv_q4_k_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint nb = K >> 8;
    uint r0 = (tg_id * 4u + sg) * 2u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    device const block_q4_K *w0 = W + ulong(r0) * nb;
    device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;
    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    float ss = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint off = b * 256u + j * 64u + l;
        device const float *xt = X + off;
        device const float *wt = Wn + off;
        float4 x0 = *(device const float4 *)(xt);
        float4 x1 = *(device const float4 *)(xt + 32u);
        ss += dot(x0, x0) + dot(x1, x1);
        x0 *= *(device const float4 *)(wt);
        x1 *= *(device const float4 *)(wt + 32u);
        float s0 = (x0.x + x0.y) + (x0.z + x0.w);
        float s1 = (x1.x + x1.y) + (x1.z + x1.w);
        a0 += q4_k_lane_dot(w0[b], j, l, x0, x1, s0, s1);
        if (ok1) a1 += q4_k_lane_dot(w1[b], j, l, x0, x1, s0, s1);
    }
    float inv = rsqrt(simd_sum(ss) / float(K) + eps);
    a0 = simd_sum(a0) * inv;
    a1 = simd_sum(a1) * inv;
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
        }
    }
}

kernel void mcpo_gemv_q8_0_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    float eps = as_type<float>(cfg[3]);
    uint nb = K >> 5;
    uint r0 = (tg_id * 4u + sg) * 2u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    device const block_q8_0 *w0 = W + ulong(r0) * nb;
    device const block_q8_0 *w1 = ok1 ? (w0 + nb) : w0;
    device const float4 *x4 = (device const float4 *)X;
    device const float4 *wn4 = (device const float4 *)Wn;
    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float ss = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib; b < nb; b += 8u) {
        uint xi = b * 8u + iq * 2u;
        float4 x0 = x4[xi], x1 = x4[xi + 1u];
        ss += dot(x0, x0) + dot(x1, x1);
        x0 *= wn4[xi]; x1 *= wn4[xi + 1u];
        a0 += q8_quarter_dot(w0[b], iq, x0, x1);
        if (ok1) a1 += q8_quarter_dot(w1[b], iq, x0, x1);
    }
    float inv = rsqrt(simd_sum(ss) / float(K) + eps);
    a0 = simd_sum(a0) * inv;
    a1 = simd_sum(a1) * inv;
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
        }
    }
}

kernel void mcpo_gemv_q4_k_nt1(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint nb = K >> 8;
    uint r0 = (tg_id * 4u + sg) * 2u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    device const block_q4_K *w0 = W + ulong(r0) * nb;
    device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;
    uint ib = lane >> 3;
    uint j = (lane >> 1) & 3u;
    uint l = (lane & 1u) * 16u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib; b < nb; b += 4u) {
        device const float *xt = X + b * 256u + j * 64u + l;
        uint4 qa = *(device const uint4 *)(w0[b].qs + j * 32u + l);
        uint4 qb = *(device const uint4 *)(w1[b].qs + j * 32u + l);
        float s0 = 0.0f, s1 = 0.0f;
        float d0_0 = 0.0f, d1_0 = 0.0f, d0_1 = 0.0f, d1_1 = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 x0 = *(device const float4 *)(xt + c * 4u);
            float4 x1 = *(device const float4 *)(xt + 32u + c * 4u);
            s0 += (x0.x + x0.y) + (x0.z + x0.w);
            s1 += (x1.x + x1.y) + (x1.z + x1.w);
            uchar4 q0 = as_type<uchar4>(qa[c]);
            d0_0 += dot(float4(q0 & 0x0Fu), x0);
            d1_0 += dot(float4(q0 >> 4), x1);
            if (ok1) {
                uchar4 q1 = as_type<uchar4>(qb[c]);
                d0_1 += dot(float4(q1 & 0x0Fu), x0);
                d1_1 += dot(float4(q1 >> 4), x1);
            }
        }
        float d1, m1, d2, m2;
        q4_k_scales(w0[b], j, d1, m1, d2, m2);
        a0 += fma(d1, d0_0, fma(-m1, s0, fma(d2, d1_0, -m2 * s1)));
        if (ok1) {
            q4_k_scales(w1[b], j, d1, m1, d2, m2);
            a1 += fma(d1, d0_1, fma(-m1, s0, fma(d2, d1_1, -m2 * s1)));
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (add_res) {
            Y[r0] += a0;
            if (ok1) Y[r0 + 1u] += a1;
        } else {
            Y[r0] = a0;
            if (ok1) Y[r0 + 1u] = a1;
        }
    }
}

template <uint NT>
kernel void mcpo_gemv_q4_k_t(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint M = cfg[3];
    uint nb = K >> 8;
    uint r0 = (tg_id * 4u + sg) * 2u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    device const block_q4_K *w0 = W + ulong(r0) * nb;
    device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;

    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    float a0[NT];
    float a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint b = 0u; b < nb; ++b) {
        device const block_q4_K &b0 = w0[b];
        device const block_q4_K &b1 = w1[b];
        uint xb = b * 256u + j * 64u + l;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            if (t < M) {
                device const float *xt = X + ulong(t) * K + xb;
                float4 x0 = *(device const float4 *)(xt);
                float4 x1 = *(device const float4 *)(xt + 32u);
                float s0 = (x0.x + x0.y) + (x0.z + x0.w);
                float s1 = (x1.x + x1.y) + (x1.z + x1.w);
                a0[t] += q4_k_lane_dot(b0, j, l, x0, x1, s0, s1);
                if (ok1) a1[t] += q4_k_lane_dot(b1, j, l, x0, x1, s0, s1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        if (t < M) {
            float s0 = simd_sum(a0[t]);
            float s1 = simd_sum(a1[t]);
            if (lane == 0u) {
                device float *yt = Y + ulong(t) * N;
                if (add_res) {
                    yt[r0] += s0;
                    if (ok1) yt[r0 + 1u] += s1;
                } else {
                    yt[r0] = s0;
                    if (ok1) yt[r0 + 1u] = s1;
                }
            }
        }
    }
}

#define INST_GEMV_Q4K(N) template [[host_name("mcpo_gemv_q4_k_nt" #N)]] kernel void mcpo_gemv_q4_k_t<N>(constant uint*, device const block_q4_K*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q4K(2)
INST_GEMV_Q4K(4)
INST_GEMV_Q4K(8)

template <uint NT>
kernel void mcpo_gemv_q8_0_t(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint M = cfg[3];
    uint nb = K >> 5;
    uint k4 = K >> 2;
    uint r0 = (tg_id * 4u + sg) * 2u;
    if (r0 >= N) return;
    bool ok1 = (r0 + 1u) < N;
    device const block_q8_0 *w0 = W + ulong(r0) * nb;
    device const block_q8_0 *w1 = ok1 ? (w0 + nb) : w0;
    device const float4 *x4 = (device const float4 *)X;

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float a0[NT];
    float a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint b = ib; b < nb; b += 8u) {
        uint xi = b * 8u + iq * 2u;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            if (t < M) {
                float4 x0 = x4[ulong(t) * k4 + xi];
                float4 x1 = x4[ulong(t) * k4 + xi + 1u];
                a0[t] += q8_quarter_dot(w0[b], iq, x0, x1);
                if (ok1) a1[t] += q8_quarter_dot(w1[b], iq, x0, x1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        if (t < M) {
            float s0 = simd_sum(a0[t]);
            float s1 = simd_sum(a1[t]);
            if (lane == 0u) {
                device float *yt = Y + ulong(t) * N;
                if (add_res) {
                    yt[r0] += s0;
                    if (ok1) yt[r0 + 1u] += s1;
                } else {
                    yt[r0] = s0;
                    if (ok1) yt[r0 + 1u] = s1;
                }
            }
        }
    }
}

#define INST_GEMV_Q8(N) template [[host_name("mcpo_gemv_q8_0_nt" #N)]] kernel void mcpo_gemv_q8_0_t<N>(constant uint*, device const block_q8_0*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q8(1)
INST_GEMV_Q8(2)
INST_GEMV_Q8(4)
INST_GEMV_Q8(8)

kernel void mcpo_gemv_q4_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_0 *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint nb = K >> 5;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= N) return;
    uint tok = tgpig.y;
    device const float4 *x4 = (device const float4 *)(X + ulong(tok) * K);
    device float *yt = Y + ulong(tok) * N;
    bool ok1 = (r0 + 1u) < N;
    device const block_q4_0 *w0 = W + ulong(r0) * nb;
    device const block_q4_0 *w1 = ok1 ? (w0 + nb) : w0;
    uint ib = lane >> 1;
    uint ih = lane & 1u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib; b < nb; b += 16u) {
        uint xi = b * 8u + ih * 2u;
        float4 x0 = x4[xi], x1 = x4[xi + 1u], x2 = x4[xi + 4u], x3 = x4[xi + 5u];
        a0 += q4_0_half_dot(w0[b], ih, x0, x1, x2, x3);
        if (ok1) a1 += q4_0_half_dot(w1[b], ih, x0, x1, x2, x3);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (add_res) { yt[r0] += a0; if (ok1) yt[r0 + 1u] += a1; }
        else { yt[r0] = a0; if (ok1) yt[r0 + 1u] = a1; }
    }
}

kernel void mcpo_gemv_f16(
    constant uint *cfg [[buffer(0)]],
    device const half *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= N) return;
    uint tok = tgpig.y;
    uint k4 = K >> 2;
    device const float4 *x4 = (device const float4 *)(X + ulong(tok) * K);
    device float *yt = Y + ulong(tok) * N;
    bool ok1 = (r0 + 1u) < N;
    device const half4 *w0 = (device const half4 *)(W + ulong(r0) * K);
    device const half4 *w1 = ok1 ? (w0 + k4) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        a0 += dot(float4(w0[i]), xv);
        if (ok1) a1 += dot(float4(w1[i]), xv);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (add_res) { yt[r0] += a0; if (ok1) yt[r0 + 1u] += a1; }
        else { yt[r0] = a0; if (ok1) yt[r0 + 1u] = a1; }
    }
}

kernel void mcpo_gemv_bf16(
    constant uint *cfg [[buffer(0)]],
    device const bfloat *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= N) return;
    uint tok = tgpig.y;
    uint k4 = K >> 2;
    device const float4 *x4 = (device const float4 *)(X + ulong(tok) * K);
    device float *yt = Y + ulong(tok) * N;
    bool ok1 = (r0 + 1u) < N;
    device const bfloat4 *w0 = (device const bfloat4 *)(W + ulong(r0) * K);
    device const bfloat4 *w1 = ok1 ? (w0 + k4) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        a0 += dot(float4(w0[i]), xv);
        if (ok1) a1 += dot(float4(w1[i]), xv);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (add_res) { yt[r0] += a0; if (ok1) yt[r0 + 1u] += a1; }
        else { yt[r0] = a0; if (ok1) yt[r0 + 1u] = a1; }
    }
}

kernel void mcpo_gemv_f32(
    constant uint *cfg [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint add_res = cfg[2];
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= N) return;
    uint tok = tgpig.y;
    uint k4 = K >> 2;
    device const float4 *x4 = (device const float4 *)(X + ulong(tok) * K);
    device float *yt = Y + ulong(tok) * N;
    bool ok1 = (r0 + 1u) < N;
    device const float4 *w0 = (device const float4 *)(W + ulong(r0) * K);
    device const float4 *w1 = ok1 ? (w0 + k4) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        a0 += dot(w0[i], xv);
        if (ok1) a1 += dot(w1[i], xv);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        if (add_res) { yt[r0] += a0; if (ok1) yt[r0 + 1u] += a1; }
        else { yt[r0] = a0; if (ok1) yt[r0 + 1u] = a1; }
    }
}

kernel void mcpo_lm_argmax_q4a_nt1(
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
    uint N = cfg[0];
    uint K = cfg[1];
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint n_strips = n_pad >> 5;
    uint s_beg = uint((ulong(tg_id) * n_strips) / n_tgs);
    uint s_end = uint((ulong(tg_id + 1u) * n_strips) / n_tgs);
    uint r_beg = s_beg << 5;
    uint r_end = min(N, s_end << 5);

    device const uint2 *wq_all = (device const uint2 *)W;
    device const half2 *wd_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));
    device const float4 *x4 = (device const float4 *)X;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        uint s = r0 >> 5, lr = r0 & 31u;
        device const uint2 *wq_s = wq_all + ulong(s) * ng * 128u + lr * 4u;
        device const half2 *wd_s = wd_all + ulong(s) * ng * 32u + lr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = lane; b < nb16; b += 32u) {
            uint xi4 = b << 2;
            float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
            float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                       + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
            v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
            uint g = b >> 2, sub = b & 3u;
            device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
            device const half2 *dg = wd_s + ulong(g) * 32u;
            half4 d01 = *(device const half4 *)(dg);
            half4 d23 = *(device const half4 *)(dg + 2u);
            a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
            a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
            a2 += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
            a3 += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_lm_argmax_q6_k_nt1(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint nb = K >> 8;
    uint ib = lane >> 4;
    uint half_idx = (lane >> 3) & 1u;
    uint l = (lane & 7u) * 4u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        device const block_q6_K *w0 = W + ulong(r0) * nb;
        device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
        device const block_q6_K *w2 = ok2 ? (w0 + 2u * nb) : w0;
        device const block_q6_K *w3 = ok3 ? (w0 + 3u * nb) : w0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = ib; b < nb; b += 2u) {
            device const float *xt = X + b * 256u + half_idx * 128u + l;
            float4 x0 = *(device const float4 *)(xt);
            float4 x1 = *(device const float4 *)(xt + 32u);
            float4 x2 = *(device const float4 *)(xt + 64u);
            float4 x3 = *(device const float4 *)(xt + 96u);
            float m0 = -32.0f * ((x0.x + x0.y) + (x0.z + x0.w));
            float m1 = -32.0f * ((x1.x + x1.y) + (x1.z + x1.w));
            float m2 = -32.0f * ((x2.x + x2.y) + (x2.z + x2.w));
            float m3 = -32.0f * ((x3.x + x3.y) + (x3.z + x3.w));
            a0 += q6_k_lane16_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            a1 += q6_k_lane16_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            a2 += q6_k_lane16_dot_s(w2[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            a3 += q6_k_lane16_dot_s(w3[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_lm_argmax_q4_k_nt1(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint nb = K >> 8;
    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        device const block_q4_K *w0 = W + ulong(r0) * nb;
        device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;
        device const block_q4_K *w2 = ok2 ? (w0 + 2u * nb) : w0;
        device const block_q4_K *w3 = ok3 ? (w0 + 3u * nb) : w0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = 0u; b < nb; ++b) {
            device const float *xt = X + b * 256u + j * 64u + l;
            float4 x0 = *(device const float4 *)(xt);
            float4 x1 = *(device const float4 *)(xt + 32u);
            float s0 = (x0.x + x0.y) + (x0.z + x0.w);
            float s1 = (x1.x + x1.y) + (x1.z + x1.w);
            a0 += q4_k_lane_dot(w0[b], j, l, x0, x1, s0, s1);
            a1 += q4_k_lane_dot(w1[b], j, l, x0, x1, s0, s1);
            a2 += q4_k_lane_dot(w2[b], j, l, x0, x1, s0, s1);
            a3 += q4_k_lane_dot(w3[b], j, l, x0, x1, s0, s1);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_lm_argmax_q8_0_nt1(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint nb = K >> 5;
    uint ib = lane >> 2;
    uint iq = lane & 3u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);
    device const float4 *x4 = (device const float4 *)X;

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        device const block_q8_0 *w0 = W + ulong(r0) * nb;
        device const block_q8_0 *w1 = ok1 ? (w0 + nb) : w0;
        device const block_q8_0 *w2 = ok2 ? (w0 + 2u * nb) : w0;
        device const block_q8_0 *w3 = ok3 ? (w0 + 3u * nb) : w0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = ib; b < nb; b += 8u) {
            uint xi = b * 8u + iq * 2u;
            float4 x0 = x4[xi], x1 = x4[xi + 1u];
            a0 += q8_quarter_dot(w0[b], iq, x0, x1);
            a1 += q8_quarter_dot(w1[b], iq, x0, x1);
            a2 += q8_quarter_dot(w2[b], iq, x0, x1);
            a3 += q8_quarter_dot(w3[b], iq, x0, x1);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_lm_argmax_q4a_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *xn_out [[buffer(4)]],
    device float *p_vals [[buffer(5)]],
    device int *p_idxs [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint nb16 = K >> 4;
    uint ng = K >> 6;
    uint k4 = K >> 2;
    uint tid = sg * 32u + lane;

    threadgroup float4 xs4[512];
    threadgroup float s_ss[2];
    device const float4 *x4_in = (device const float4 *)X;
    device const float4 *wn4 = (device const float4 *)Wn;
    float ss = 0.0f;
    for (uint i = tid; i < k4; i += 64u) {
        float4 v = x4_in[i];
        ss += dot(v, v);
        xs4[i] = v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_ss[0] + s_ss[1]) / float(K) + eps);
    if (tg_id == 0u) {
        device float4 *xn4 = (device float4 *)xn_out;
        for (uint i = tid; i < k4; i += 64u) {
            float4 nv = xs4[i] * inv * wn4[i];
            xs4[i] = nv;
            xn4[i] = nv;
        }
    } else {
        for (uint i = tid; i < k4; i += 64u) {
            xs4[i] = xs4[i] * inv * wn4[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_pad = (N + 31u) & ~31u;
    uint n_strips = n_pad >> 5;
    uint s_beg = uint((ulong(tg_id) * n_strips) / n_tgs);
    uint s_end = uint((ulong(tg_id + 1u) * n_strips) / n_tgs);
    uint r_beg = s_beg << 5;
    uint r_end = min(N, s_end << 5);

    device const uint2 *wq_all = (device const uint2 *)W;
    device const half2 *wd_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        uint s = r0 >> 5, lr = r0 & 31u;
        device const uint2 *wq_s = wq_all + ulong(s) * ng * 128u + lr * 4u;
        device const half2 *wd_s = wd_all + ulong(s) * ng * 32u + lr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = lane; b < nb16; b += 32u) {
            uint xi4 = b << 2;
            float4 v0 = xs4[xi4], v1 = xs4[xi4 + 1u], v2 = xs4[xi4 + 2u], v3 = xs4[xi4 + 3u];
            float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                       + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
            v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
            uint g = b >> 2, sub = b & 3u;
            device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
            device const half2 *dg = wd_s + ulong(g) * 32u;
            half4 d01 = *(device const half4 *)(dg);
            half4 d23 = *(device const half4 *)(dg + 2u);
            a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
            a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
            a2 += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
            a3 += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_lm_argmax_q6_k_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *xn_out [[buffer(4)]],
    device float *p_vals [[buffer(5)]],
    device int *p_idxs [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint nb = K >> 8;
    uint k4 = K >> 2;
    uint tid = sg * 32u + lane;

    threadgroup float4 xs4[512];
    threadgroup float s_ss[2];
    device const float4 *x4_in = (device const float4 *)X;
    device const float4 *wn4 = (device const float4 *)Wn;
    float ss = 0.0f;
    for (uint i = tid; i < k4; i += 64u) {
        float4 v = x4_in[i];
        ss += dot(v, v);
        xs4[i] = v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_ss[0] + s_ss[1]) / float(K) + eps);
    if (tg_id == 0u) {
        device float4 *xn4 = (device float4 *)xn_out;
        for (uint i = tid; i < k4; i += 64u) {
            float4 nv = xs4[i] * inv * wn4[i];
            xs4[i] = nv;
            xn4[i] = nv;
        }
    } else {
        for (uint i = tid; i < k4; i += 64u) {
            xs4[i] = xs4[i] * inv * wn4[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ib = lane >> 4;
    uint half_idx = (lane >> 3) & 1u;
    uint l = (lane & 7u) * 4u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        device const block_q6_K *w0 = W + ulong(r0) * nb;
        device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
        device const block_q6_K *w2 = ok2 ? (w0 + 2u * nb) : w0;
        device const block_q6_K *w3 = ok3 ? (w0 + 3u * nb) : w0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = ib; b < nb; b += 2u) {
            uint xt4 = b * 64u + half_idx * 32u + (l >> 2);
            float4 x0 = xs4[xt4];
            float4 x1 = xs4[xt4 + 8u];
            float4 x2 = xs4[xt4 + 16u];
            float4 x3 = xs4[xt4 + 24u];
            float m0 = -32.0f * ((x0.x + x0.y) + (x0.z + x0.w));
            float m1 = -32.0f * ((x1.x + x1.y) + (x1.z + x1.w));
            float m2 = -32.0f * ((x2.x + x2.y) + (x2.z + x2.w));
            float m3 = -32.0f * ((x3.x + x3.y) + (x3.z + x3.w));
            a0 += q6_k_lane16_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            a1 += q6_k_lane16_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            a2 += q6_k_lane16_dot_s(w2[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            a3 += q6_k_lane16_dot_s(w3[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_lm_argmax_q4_k_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *xn_out [[buffer(4)]],
    device float *p_vals [[buffer(5)]],
    device int *p_idxs [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint nb = K >> 8;
    uint k4 = K >> 2;
    uint tid = sg * 32u + lane;

    threadgroup float4 xs4[512];
    threadgroup float s_ss[2];
    device const float4 *x4_in = (device const float4 *)X;
    device const float4 *wn4 = (device const float4 *)Wn;
    float ss = 0.0f;
    for (uint i = tid; i < k4; i += 64u) {
        float4 v = x4_in[i];
        ss += dot(v, v);
        xs4[i] = v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_ss[0] + s_ss[1]) / float(K) + eps);
    if (tg_id == 0u) {
        device float4 *xn4 = (device float4 *)xn_out;
        for (uint i = tid; i < k4; i += 64u) {
            float4 nv = xs4[i] * inv * wn4[i];
            xs4[i] = nv;
            xn4[i] = nv;
        }
    } else {
        for (uint i = tid; i < k4; i += 64u) {
            xs4[i] = xs4[i] * inv * wn4[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        device const block_q4_K *w0 = W + ulong(r0) * nb;
        device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;
        device const block_q4_K *w2 = ok2 ? (w0 + 2u * nb) : w0;
        device const block_q4_K *w3 = ok3 ? (w0 + 3u * nb) : w0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = 0u; b < nb; ++b) {
            uint xt4 = b * 64u + j * 16u + (l >> 2);
            float4 x0 = xs4[xt4];
            float4 x1 = xs4[xt4 + 8u];
            float s0 = (x0.x + x0.y) + (x0.z + x0.w);
            float s1 = (x1.x + x1.y) + (x1.z + x1.w);
            a0 += q4_k_lane_dot(w0[b], j, l, x0, x1, s0, s1);
            a1 += q4_k_lane_dot(w1[b], j, l, x0, x1, s0, s1);
            a2 += q4_k_lane_dot(w2[b], j, l, x0, x1, s0, s1);
            a3 += q4_k_lane_dot(w3[b], j, l, x0, x1, s0, s1);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_lm_argmax_q8_0_nt1_rms(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device const float *Wn [[buffer(3)]],
    device float *xn_out [[buffer(4)]],
    device float *p_vals [[buffer(5)]],
    device int *p_idxs [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint nb = K >> 5;
    uint k4 = K >> 2;
    uint tid = sg * 32u + lane;

    threadgroup float4 xs4[512];
    threadgroup float s_ss[2];
    device const float4 *x4_in = (device const float4 *)X;
    device const float4 *wn4 = (device const float4 *)Wn;
    float ss = 0.0f;
    for (uint i = tid; i < k4; i += 64u) {
        float4 v = x4_in[i];
        ss += dot(v, v);
        xs4[i] = v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_ss[0] + s_ss[1]) / float(K) + eps);
    if (tg_id == 0u) {
        device float4 *xn4 = (device float4 *)xn_out;
        for (uint i = tid; i < k4; i += 64u) {
            float4 nv = xs4[i] * inv * wn4[i];
            xs4[i] = nv;
            xn4[i] = nv;
        }
    } else {
        for (uint i = tid; i < k4; i += 64u) {
            xs4[i] = xs4[i] * inv * wn4[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = r_beg + sg * 4u; r0 < r_end; r0 += 8u) {
        bool ok1 = (r0 + 1u) < r_end, ok2 = (r0 + 2u) < r_end, ok3 = (r0 + 3u) < r_end;
        device const block_q8_0 *w0 = W + ulong(r0) * nb;
        device const block_q8_0 *w1 = ok1 ? (w0 + nb) : w0;
        device const block_q8_0 *w2 = ok2 ? (w0 + 2u * nb) : w0;
        device const block_q8_0 *w3 = ok3 ? (w0 + 3u * nb) : w0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = ib; b < nb; b += 8u) {
            uint xi = b * 8u + iq * 2u;
            float4 x0 = xs4[xi], x1 = xs4[xi + 1u];
            a0 += q8_quarter_dot(w0[b], iq, x0, x1);
            a1 += q8_quarter_dot(w1[b], iq, x0, x1);
            a2 += q8_quarter_dot(w2[b], iq, x0, x1);
            a3 += q8_quarter_dot(w3[b], iq, x0, x1);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > bv || (a0 == bv && int(r0) < bi)) { bv = a0; bi = int(r0); }
            if (ok1 && (a1 > bv || (a1 == bv && int(r0 + 1u) < bi))) { bv = a1; bi = int(r0 + 1u); }
            if (ok2 && (a2 > bv || (a2 == bv && int(r0 + 2u) < bi))) { bv = a2; bi = int(r0 + 2u); }
            if (ok3 && (a3 > bv || (a3 == bv && int(r0 + 3u) < bi))) { bv = a3; bi = int(r0 + 3u); }
        }
    }

    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bool pick1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
        p_vals[tg_id] = pick1 ? sv[1] : sv[0];
        p_idxs[tg_id] = pick1 ? si[1] : si[0];
    }
}

kernel void mcpo_mm_q4a_lm_argmax_s1(
    constant uint *cfg [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint M = cfg[2];
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint n_tiles = (N + 63u) >> 6;
    uint t_beg = uint((ulong(tg_id) * n_tiles) / n_tgs);
    uint t_end = uint((ulong(tg_id + 1u) * n_tiles) / n_tgs);
    uint r_beg = t_beg << 6;
    uint r_end = min(N, t_end << 6);

    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    uint c = fc >> 1;
    device const uint4 *wq_all = (device const uint4 *)W;
    device const half2 *wd_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));

    float bv0 = -INFINITY, bv1 = -INFINITY;
    int bi0 = 0, bi1 = 0;

    threadgroup half As[2 * 1024];
    uint buf = 0u;

    for (uint r_tile = r_beg; r_tile < r_end; r_tile += 64u) {
        uint r_base = r_tile + sg * 16u;
        uint s = r_base >> 5;
        uint lr0 = (r_base & 31u) + fr;
        uint lr1 = lr0 + 8u;
        bool valid_s = r_base < n_pad;
        device const uint4 *wq_s = wq_all + (valid_s ? (ulong(s) * ng * 64u) : 0ul);
        device const half2 *wd_s = wd_all + (valid_s ? (ulong(s) * ng * 32u) : 0ul);

        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < K; k0 += 128u) {
            threadgroup half *cur_As = As + buf * 1024u;
            mcpo_q4a_fill_as_k128(X, K, M, k0, tid, 128u, cur_As);
            uint bi = (k0 >> 5) + c;
            uint g = bi >> 1, h32 = bi & 1u;
            uint4 q0 = wq_s[ulong(g) * 64u + lr0 * 2u + h32];
            uint4 q1 = wq_s[ulong(g) * 64u + lr1 * 2u + h32];
            half2 dm0 = wd_s[ulong(g) * 32u + lr0];
            half2 dm1 = wd_s[ulong(g) * 32u + lr1];
            half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
            half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                simdgroup_half8x8 Xm, W0, W1;
                simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
                uint widx = j >> 2, shf = (j & 3u) << 3;
                half2 w0 = q4a_deq2_h2((q0[widx] >> shf) & 0xFFu, s0, m0);
                half2 w1 = q4a_deq2_h2((q1[widx] >> shf) & 0xFFu, s1, m1);
                W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
                W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
                simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
                simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
            }
            buf ^= 1u;
        }
        uint row0 = r_base + fr;
        uint row1 = r_base + 8u + fr;
        if (row0 < r_end) {
            float v0 = mc0.thread_elements()[0];
            float v1 = mc0.thread_elements()[1];
            if (v0 > bv0 || (v0 == bv0 && int(row0) < bi0)) { bv0 = v0; bi0 = int(row0); }
            if (v1 > bv1 || (v1 == bv1 && int(row0) < bi1)) { bv1 = v1; bi1 = int(row0); }
        }
        if (row1 < r_end) {
            float v0 = mc1.thread_elements()[0];
            float v1 = mc1.thread_elements()[1];
            if (v0 > bv0 || (v0 == bv0 && int(row1) < bi0)) { bv0 = v0; bi0 = int(row1); }
            if (v1 > bv1 || (v1 == bv1 && int(row1) < bi1)) { bv1 = v1; bi1 = int(row1); }
        }
    }

    threadgroup float tv[8][32];
    threadgroup int ti[8][32];
    uint slot = sg * 8u + fr;
    tv[fc][slot] = bv0;
    ti[fc][slot] = bi0;
    tv[fc + 1u][slot] = bv1;
    ti[fc + 1u][slot] = bi1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = sg; t < M; t += 4u) {
        float v = tv[t][lane];
        int idx = ti[t][lane];
        float mx = simd_max(v);
        int cand = (v == mx) ? idx : 0x7FFFFFFF;
        int best_i = simd_min(cand);
        if (lane == 0u) {
            p_vals[ulong(t) * n_tgs + tg_id] = mx;
            p_idxs[ulong(t) * n_tgs + tg_id] = best_i;
        }
    }
}

kernel void mcpo_lm_argmax_q4a_s1(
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
    uint N = cfg[0];
    uint K = cfg[1];
    uint M = cfg[2];
    uint nb = K >> 5;
    uint ng = K >> 6;
    uint n_pad = (N + 31u) & ~31u;
    uint k4 = K >> 2;
    uint ib = lane >> 2;
    uint iq = lane & 3u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    device const uint *wq_all = (device const uint *)W;
    device const half2 *wd_all = (device const half2 *)(W + ulong(n_pad) * (K >> 1));
    device const float4 *x4 = (device const float4 *)X;

    float bv[8];
    int bi[8];
    for (uint t = 0u; t < 8u; ++t) { bv[t] = -INFINITY; bi[t] = 0; }

    for (uint r = r_beg + sg; r < r_end; r += 4u) {
        uint s = r >> 5, lr = r & 31u;
        device const uint *wq_s = wq_all + ulong(s) * ng * 256u + lr * 8u;
        device const half2 *wd_s = wd_all + ulong(s) * ng * 32u + lr;
        float acc[8];
        for (uint t = 0u; t < M; ++t) acc[t] = 0.0f;
        for (uint b = ib; b < nb; b += 8u) {
            uint g = b >> 1;
            uint q = wq_s[ulong(g) * 256u + (b & 1u) * 4u + iq];
            half2 dm = wd_s[ulong(g) * 32u];
            uint xi = (b << 3) + (iq << 1);
            for (uint t = 0u; t < M; ++t) {
                float4 x0 = x4[ulong(t) * k4 + xi];
                float4 x1 = x4[ulong(t) * k4 + xi + 1u];
                acc[t] += q4a_dot8_h(q, x0, x1, dm);
            }
        }
        for (uint t = 0u; t < M; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0u && (s > bv[t] || (s == bv[t] && int(r) < bi[t]))) {
                bv[t] = s;
                bi[t] = int(r);
            }
        }
    }

    threadgroup float sv[8][4];
    threadgroup int si[8][4];
    if (lane == 0u) {
        for (uint t = 0u; t < M; ++t) { sv[t][sg] = bv[t]; si[t][sg] = bi[t]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float best = sv[lane][0];
        int idx = si[lane][0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[lane][s] > best || (sv[lane][s] == best && si[lane][s] < idx)) {
                best = sv[lane][s];
                idx = si[lane][s];
            }
        }
        p_vals[ulong(lane) * n_tgs + tg_id] = best;
        p_idxs[ulong(lane) * n_tgs + tg_id] = idx;
    }
}

kernel void mcpo_lm_argmax_q6_k_s1(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint M = cfg[2];
    uint nb = K >> 8;
    uint half_idx = lane >> 4;
    uint l = (lane & 15u) * 2u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    float bv[8];
    int bi[8];
    for (uint t = 0u; t < 8u; ++t) { bv[t] = -INFINITY; bi[t] = 0; }

    for (uint r = r_beg + sg; r < r_end; r += 4u) {
        device const block_q6_K *wr = W + ulong(r) * nb;
        float acc[8];
        for (uint t = 0u; t < M; ++t) acc[t] = 0.0f;
        for (uint b = 0u; b < nb; ++b) {
            device const block_q6_K &blk = wr[b];
            uint xb = b * 256u + half_idx * 128u + l;
            for (uint t = 0u; t < M; ++t) {
                device const float *xt = X + ulong(t) * K + xb;
                float2 x0 = *(device const float2 *)(xt);
                float2 x1 = *(device const float2 *)(xt + 32u);
                float2 x2 = *(device const float2 *)(xt + 64u);
                float2 x3 = *(device const float2 *)(xt + 96u);
                acc[t] += q6_k_lane8_dot(blk, half_idx, l, x0, x1, x2, x3);
            }
        }
        for (uint t = 0u; t < M; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0u && (s > bv[t] || (s == bv[t] && int(r) < bi[t]))) {
                bv[t] = s;
                bi[t] = int(r);
            }
        }
    }

    threadgroup float sv[8][4];
    threadgroup int si[8][4];
    if (lane == 0u) {
        for (uint t = 0u; t < M; ++t) { sv[t][sg] = bv[t]; si[t][sg] = bi[t]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float best = sv[lane][0];
        int idx = si[lane][0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[lane][s] > best || (sv[lane][s] == best && si[lane][s] < idx)) {
                best = sv[lane][s];
                idx = si[lane][s];
            }
        }
        p_vals[ulong(lane) * n_tgs + tg_id] = best;
        p_idxs[ulong(lane) * n_tgs + tg_id] = idx;
    }
}

kernel void mcpo_lm_argmax_q4_k_s1(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint M = cfg[2];
    uint nb = K >> 8;
    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);

    float bv[8];
    int bi[8];
    for (uint t = 0u; t < 8u; ++t) { bv[t] = -INFINITY; bi[t] = 0; }

    for (uint r = r_beg + sg; r < r_end; r += 4u) {
        device const block_q4_K *wr = W + ulong(r) * nb;
        float acc[8];
        for (uint t = 0u; t < M; ++t) acc[t] = 0.0f;
        for (uint b = 0u; b < nb; ++b) {
            device const block_q4_K &blk = wr[b];
            uint xb = b * 256u + j * 64u + l;
            for (uint t = 0u; t < M; ++t) {
                device const float *xt = X + ulong(t) * K + xb;
                float4 x0 = *(device const float4 *)(xt);
                float4 x1 = *(device const float4 *)(xt + 32u);
                float s0 = (x0.x + x0.y) + (x0.z + x0.w);
                float s1 = (x1.x + x1.y) + (x1.z + x1.w);
                acc[t] += q4_k_lane_dot(blk, j, l, x0, x1, s0, s1);
            }
        }
        for (uint t = 0u; t < M; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0u && (s > bv[t] || (s == bv[t] && int(r) < bi[t]))) {
                bv[t] = s;
                bi[t] = int(r);
            }
        }
    }

    threadgroup float sv[8][4];
    threadgroup int si[8][4];
    if (lane == 0u) {
        for (uint t = 0u; t < M; ++t) { sv[t][sg] = bv[t]; si[t][sg] = bi[t]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float best = sv[lane][0];
        int idx = si[lane][0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[lane][s] > best || (sv[lane][s] == best && si[lane][s] < idx)) {
                best = sv[lane][s];
                idx = si[lane][s];
            }
        }
        p_vals[ulong(lane) * n_tgs + tg_id] = best;
        p_idxs[ulong(lane) * n_tgs + tg_id] = idx;
    }
}

kernel void mcpo_lm_argmax_q8_0_s1(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    device float *p_vals [[buffer(3)]],
    device int *p_idxs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint n_tgs [[threadgroups_per_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint N = cfg[0];
    uint K = cfg[1];
    uint M = cfg[2];
    uint nb = K >> 5;
    uint k4 = K >> 2;
    uint ib = lane >> 2;
    uint iq = lane & 3u;
    uint chunk = (N + n_tgs - 1u) / n_tgs;
    uint r_beg = tg_id * chunk;
    uint r_end = min(N, r_beg + chunk);
    device const float4 *x4 = (device const float4 *)X;

    float bv[8];
    int bi[8];
    for (uint t = 0u; t < 8u; ++t) { bv[t] = -INFINITY; bi[t] = 0; }

    for (uint r = r_beg + sg; r < r_end; r += 4u) {
        device const block_q8_0 *wr = W + ulong(r) * nb;
        float acc[8];
        for (uint t = 0u; t < M; ++t) acc[t] = 0.0f;
        for (uint b = ib; b < nb; b += 8u) {
            uint xi = b * 8u + iq * 2u;
            for (uint t = 0u; t < M; ++t) {
                float4 x0 = x4[ulong(t) * k4 + xi];
                float4 x1 = x4[ulong(t) * k4 + xi + 1u];
                acc[t] += q8_quarter_dot(wr[b], iq, x0, x1);
            }
        }
        for (uint t = 0u; t < M; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0u && (s > bv[t] || (s == bv[t] && int(r) < bi[t]))) {
                bv[t] = s;
                bi[t] = int(r);
            }
        }
    }

    threadgroup float sv[8][4];
    threadgroup int si[8][4];
    if (lane == 0u) {
        for (uint t = 0u; t < M; ++t) { sv[t][sg] = bv[t]; si[t][sg] = bi[t]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
        float best = sv[lane][0];
        int idx = si[lane][0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[lane][s] > best || (sv[lane][s] == best && si[lane][s] < idx)) {
                best = sv[lane][s];
                idx = si[lane][s];
            }
        }
        p_vals[ulong(lane) * n_tgs + tg_id] = best;
        p_idxs[ulong(lane) * n_tgs + tg_id] = idx;
    }
}

kernel void mcpo_gdn_ba_proj_rms(
    constant uint *cfg [[buffer(0)]],
    device const half *w_ba [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *w_norm [[buffer(3)]],
    device const float *ssm_a [[buffer(4)]],
    device const float *ssm_dt [[buffer(5)]],
    device float *bg_out [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hv = cfg[0];
    uint dim = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint h = tgpig.x * 4u + sg;
    if (h >= hv) return;
    uint d4 = dim >> 2;
    device const half4 *wa = (device const half4 *)(w_ba + ulong(h) * dim);
    device const half4 *wb = (device const half4 *)(w_ba + ulong(hv + h) * dim);
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *wn4 = (device const float4 *)w_norm;
    float ss = 0.0f, aa = 0.0f, ab = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 xv = x4[i];
        ss += dot(xv, xv);
        xv *= wn4[i];
        aa += dot(float4(wa[i]), xv);
        ab += dot(float4(wb[i]), xv);
    }
    float inv = rsqrt(simd_sum(ss) / float(dim) + eps);
    aa = simd_sum(aa) * inv;
    ab = simd_sum(ab) * inv;
    if (lane == 0u) {
        float b = sigmoid_f(ab);
        float av = aa + ssm_dt[h];
        float sp = av > 20.0f ? av : log(1.0f + exp(av));
        bg_out[h] = b;
        bg_out[hv + h] = ssm_a[h] * sp;
    }
}

kernel void mcpo_gdn_ba_proj(
    constant uint *cfg [[buffer(0)]],
    device const half *w_ba [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *ssm_a [[buffer(3)]],
    device const float *ssm_dt [[buffer(4)]],
    device float *bg_out [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hv = cfg[0];
    uint dim = cfg[1];
    uint h = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (h >= hv) return;
    uint d4 = dim >> 2;
    device const half4 *wa = (device const half4 *)(w_ba + ulong(h) * dim);
    device const half4 *wb = (device const half4 *)(w_ba + ulong(hv + h) * dim);
    device const float4 *x4 = (device const float4 *)(x + ulong(tok) * dim);
    float aa = 0.0f, ab = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 xv = x4[i];
        aa += dot(float4(wa[i]), xv);
        ab += dot(float4(wb[i]), xv);
    }
    aa = simd_sum(aa);
    ab = simd_sum(ab);
    if (lane == 0u) {
        float b = sigmoid_f(ab);
        float av = aa + ssm_dt[h];
        float sp = av > 20.0f ? av : log(1.0f + exp(av));
        bg_out[ulong(tok) * (2u * hv) + h] = b;
        bg_out[ulong(tok) * (2u * hv) + hv + h] = ssm_a[h] * sp;
    }
}

kernel void mcpo_gdn_ba_act(
    constant uint *cfg [[buffer(0)]],
    device const float *alpha_in [[buffer(1)]],
    device const float *beta_in [[buffer(2)]],
    device const float *ssm_a [[buffer(3)]],
    device const float *ssm_dt [[buffer(4)]],
    device float *bg_out [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint hv = cfg[0];
    uint n_tok = cfg[1];
    uint h = tid.x;
    uint t = tid.y;
    if (h >= hv || t >= n_tok) return;
    float b = sigmoid_f(beta_in[ulong(t) * hv + h]);
    float av = alpha_in[ulong(t) * hv + h] + ssm_dt[h];
    float sp = av > 20.0f ? av : log(1.0f + exp(av));
    float g = ssm_a[h] * sp;
    bg_out[ulong(t) * (2u * hv) + h] = b;
    bg_out[ulong(t) * (2u * hv) + hv + h] = g;
}

kernel void mcpo_gdn_conv_l2_step128(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *w_conv [[buffer(2)]],
    device float *conv_state [[buffer(3)]],
    device float *conv_out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    float eps = as_type<float>(cfg[4]);
    uint qkv_dim = (2u * hk + hv) * 128u;
    uint head = tgpig.x;
    uint seq_idx = tgpig.y;
    if (head >= 2u * hk + hv) return;
    uint c0 = head * 128u + lane * 4u;

    device const float4 *wc = (device const float4 *)(w_conv + ulong(c0) * 4ul);
    float4 wa = wc[0], wb = wc[1], wd = wc[2], we = wc[3];
    float4 w0 = float4(wa.x, wb.x, wd.x, we.x);
    float4 w1 = float4(wa.y, wb.y, wd.y, we.y);
    float4 w2 = float4(wa.z, wb.z, wd.z, we.z);
    float4 w3 = float4(wa.w, wb.w, wd.w, we.w);

    device float4 *cs4 = (device float4 *)(conv_state + ulong(seq_idx) * 3ul * qkv_dim + ulong(c0) * 3ul);
    float4 s0 = cs4[0], s1 = cs4[1], s2 = cs4[2];
    float4 h0 = float4(s0.x, s0.w, s1.z, s2.y);
    float4 h1 = float4(s0.y, s1.x, s1.w, s2.z);
    float4 h2 = float4(s0.z, s1.y, s2.x, s2.w);
    float4 x = *(device const float4 *)(qkv_in + ulong(seq_idx) * qkv_dim + c0);
    float4 acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));

    cs4[0] = float4(h1.x, h2.x, x.x, h1.y);
    cs4[1] = float4(h2.y, x.y, h1.z, h2.z);
    cs4[2] = float4(x.z, h1.w, h2.w, x.w);

    float4 sv = acc / (1.0f + exp(-acc));
    if (head < 2u * hk) {
        float inv = rsqrt(simd_sum(dot(sv, sv)) + eps);
        sv *= inv;
    }
    *(device float4 *)(conv_out + ulong(seq_idx) * qkv_dim + c0) = sv;
}

kernel void mcpo_gdn_conv_l2_step(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *w_conv [[buffer(2)]],
    device float *conv_state [[buffer(3)]],
    device float *conv_out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint sd = cfg[2];
    uint ck = cfg[3];
    float eps = as_type<float>(cfg[4]);
    uint qkv_dim = (2u * hk + hv) * sd;
    uint hist = ck - 1u;
    uint head = tgpig.x * 2u + sg;
    uint seq_idx = tgpig.y;
    if (head >= 2u * hk + hv) return;

    device const float *qin = qkv_in + ulong(seq_idx) * qkv_dim;
    device float *cs = conv_state + ulong(seq_idx) * hist * qkv_dim;
    device float *cout = conv_out + ulong(seq_idx) * qkv_dim;

    uint elems_per_lane = sd >> 5;
    float vals[4];
    float sq = 0.0f;
    for (uint e = 0u; e < elems_per_lane; ++e) {
        uint c = head * sd + lane * elems_per_lane + e;
        float acc = 0.0f;
        for (uint k = 0u; k < hist; ++k) {
            acc += cs[ulong(c) * hist + k] * w_conv[ulong(c) * ck + k];
        }
        float cur_v = qin[c];
        acc += cur_v * w_conv[ulong(c) * ck + hist];
        for (uint k = 0u; k + 1u < hist; ++k) {
            cs[ulong(c) * hist + k] = cs[ulong(c) * hist + k + 1u];
        }
        if (hist > 0u) cs[ulong(c) * hist + hist - 1u] = cur_v;
        float sv = silu_f(acc);
        vals[e] = sv;
        sq += sv * sv;
    }
    if (head < 2u * hk) {
        float inv = rsqrt(simd_sum(sq) + eps);
        for (uint e = 0u; e < elems_per_lane; ++e) vals[e] *= inv;
    }
    for (uint e = 0u; e < elems_per_lane; ++e) {
        uint c = head * sd + lane * elems_per_lane + e;
        cout[c] = vals[e];
    }
}

kernel void mcpo_gdn_conv_l2_pf_par(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *w_conv [[buffer(2)]],
    device const float *conv_state [[buffer(3)]],
    device float *conv_out [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint sd = cfg[2];
    uint ck = cfg[3];
    float eps = as_type<float>(cfg[4]);
    uint n_tok = cfg[5];
    uint qkv_dim = (2u * hk + hv) * sd;
    uint hist = ck - 1u;
    uint head = tgpig.x;
    uint t = tgpig.y;
    uint seq_idx = tgpig.z;
    if (head >= 2u * hk + hv || t >= n_tok) return;

    device const float *cs = conv_state + ulong(seq_idx) * hist * qkv_dim;
    ulong seq_tok_base = ulong(seq_idx) * n_tok;
    uint epl = sd >> 5;
    float vals[4];
    float sq = 0.0f;
    for (uint e = 0u; e < epl; ++e) {
        uint c = head * sd + lane * epl + e;
        float acc = 0.0f;
        for (uint k = 0u; k < ck; ++k) {
            int src_t = int(t) + int(k) - int(hist);
            float v = (src_t < 0)
                ? cs[ulong(c) * hist + uint(int(hist) + src_t)]
                : qkv_in[(seq_tok_base + uint(src_t)) * qkv_dim + c];
            acc += v * w_conv[ulong(c) * ck + k];
        }
        float sv = silu_f(acc);
        vals[e] = sv;
        sq += sv * sv;
    }
    if (head < 2u * hk) {
        float inv = rsqrt(simd_sum(sq) + eps);
        for (uint e = 0u; e < epl; ++e) vals[e] *= inv;
    }
    device float *cout = conv_out + (seq_tok_base + t) * qkv_dim;
    for (uint e = 0u; e < epl; ++e) {
        uint c = head * sd + lane * epl + e;
        cout[c] = vals[e];
    }
}

kernel void mcpo_gdn_conv_l2_pf128(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *w_conv [[buffer(2)]],
    device const float *conv_state [[buffer(3)]],
    device float *conv_out [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    float eps = as_type<float>(cfg[4]);
    uint n_tok = cfg[5];
    uint qkv_dim = (2u * hk + hv) * 128u;
    uint head = tgpig.x;
    uint t0 = tgpig.y * 16u;
    uint seq_idx = tgpig.z;
    if (head >= 2u * hk + hv || t0 >= n_tok) return;
    uint tn = min(16u, n_tok - t0);
    uint c0 = head * 128u + lane * 4u;
    ulong seq_tok_base = ulong(seq_idx) * n_tok;

    device const float4 *wc = (device const float4 *)(w_conv + ulong(c0) * 4ul);
    float4 wa = wc[0];
    float4 wb = wc[1];
    float4 wd = wc[2];
    float4 we = wc[3];
    float4 w0 = float4(wa.x, wb.x, wd.x, we.x);
    float4 w1 = float4(wa.y, wb.y, wd.y, we.y);
    float4 w2 = float4(wa.z, wb.z, wd.z, we.z);
    float4 w3 = float4(wa.w, wb.w, wd.w, we.w);

    float4 h0, h1, h2;
    if (t0 == 0u) {
        device const float *cs = conv_state + ulong(seq_idx) * 3ul * qkv_dim + ulong(c0) * 3ul;
        h0 = float4(cs[0], cs[3], cs[6], cs[9]);
        h1 = float4(cs[1], cs[4], cs[7], cs[10]);
        h2 = float4(cs[2], cs[5], cs[8], cs[11]);
    } else {
        h0 = *(device const float4 *)(qkv_in + (seq_tok_base + t0 - 3u) * qkv_dim + c0);
        h1 = *(device const float4 *)(qkv_in + (seq_tok_base + t0 - 2u) * qkv_dim + c0);
        h2 = *(device const float4 *)(qkv_in + (seq_tok_base + t0 - 1u) * qkv_dim + c0);
    }

    for (uint dt = 0u; dt < tn; ++dt) {
        ulong tidx = seq_tok_base + t0 + dt;
        float4 x = *(device const float4 *)(qkv_in + tidx * qkv_dim + c0);
        float4 acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
        h0 = h1;
        h1 = h2;
        h2 = x;
        float4 sv = acc / (1.0f + exp(-acc));
        if (head < 2u * hk) {
            float inv = rsqrt(simd_sum(dot(sv, sv)) + eps);
            sv *= inv;
        }
        *(device float4 *)(conv_out + tidx * qkv_dim + c0) = sv;
    }
}

kernel void mcpo_gdn_conv_commit(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint qkv_dim = cfg[0];
    uint hist = cfg[1];
    uint n_tok = cfg[2];
    uint c = tid.x;
    uint seq_idx = tid.y;
    if (c >= qkv_dim) return;
    device float *cs = conv_state + ulong(seq_idx) * hist * qkv_dim + ulong(c) * hist;
    ulong seq_tok_base = ulong(seq_idx) * n_tok;
    float nv[3];
    for (uint k = 0u; k < hist; ++k) {
        int src_t = int(n_tok) - int(hist) + int(k);
        nv[k] = (src_t < 0)
            ? cs[uint(int(hist) + src_t)]
            : qkv_in[(seq_tok_base + uint(src_t)) * qkv_dim + c];
    }
    for (uint k = 0u; k < hist; ++k) cs[k] = nv[k];
}

kernel void mcpo_gdn_conv_l2_prefill(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *w_conv [[buffer(2)]],
    device float *conv_state [[buffer(3)]],
    device float *conv_out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint sd = cfg[2];
    uint ck = cfg[3];
    float eps = as_type<float>(cfg[4]);
    uint n_tok = cfg[5];
    uint qkv_dim = (2u * hk + hv) * sd;
    uint hist = ck - 1u;
    uint head = tgpig.x;
    uint seq_idx = tgpig.y;
    if (head >= 2u * hk + hv) return;

    device float *cs = conv_state + ulong(seq_idx) * hist * qkv_dim;
    uint elems_per_lane = sd >> 5;
    float hbuf[4][3];
    for (uint e = 0u; e < elems_per_lane; ++e) {
        uint c = head * sd + lane * elems_per_lane + e;
        for (uint k = 0u; k < hist; ++k) hbuf[e][k] = cs[ulong(c) * hist + k];
    }

    for (uint t = 0u; t < n_tok; ++t) {
        device const float *qin = qkv_in + ulong(seq_idx * n_tok + t) * qkv_dim;
        device float *cout = conv_out + ulong(seq_idx * n_tok + t) * qkv_dim;
        float vals[4];
        float sq = 0.0f;
        for (uint e = 0u; e < elems_per_lane; ++e) {
            uint c = head * sd + lane * elems_per_lane + e;
            float acc = 0.0f;
            for (uint k = 0u; k < hist; ++k) acc += hbuf[e][k] * w_conv[ulong(c) * ck + k];
            float cur_v = qin[c];
            acc += cur_v * w_conv[ulong(c) * ck + hist];
            for (uint k = 0u; k + 1u < hist; ++k) hbuf[e][k] = hbuf[e][k + 1u];
            if (hist > 0u) hbuf[e][hist - 1u] = cur_v;
            float sv = silu_f(acc);
            vals[e] = sv;
            sq += sv * sv;
        }
        if (head < 2u * hk) {
            float inv = rsqrt(simd_sum(sq) + eps);
            for (uint e = 0u; e < elems_per_lane; ++e) vals[e] *= inv;
        }
        for (uint e = 0u; e < elems_per_lane; ++e) {
            uint c = head * sd + lane * elems_per_lane + e;
            cout[c] = vals[e];
        }
    }

    for (uint e = 0u; e < elems_per_lane; ++e) {
        uint c = head * sd + lane * elems_per_lane + e;
        for (uint k = 0u; k < hist; ++k) cs[ulong(c) * hist + k] = hbuf[e][k];
    }
}

static inline float4 gdn_conv4_step(
    uint c0,
    device const float *qkv_in,
    device const float *w_conv,
    device const float *conv_src,
    device float *conv_dst,
    bool do_write)
{
    device const float4 *wc = (device const float4 *)(w_conv + ulong(c0) * 4ul);
    float4 wa = wc[0], wb = wc[1], wd = wc[2], we = wc[3];
    float4 w0 = float4(wa.x, wb.x, wd.x, we.x);
    float4 w1 = float4(wa.y, wb.y, wd.y, we.y);
    float4 w2 = float4(wa.z, wb.z, wd.z, we.z);
    float4 w3 = float4(wa.w, wb.w, wd.w, we.w);
    device const float4 *cs4 = (device const float4 *)(conv_src + ulong(c0) * 3ul);
    float4 s0 = cs4[0], s1 = cs4[1], s2 = cs4[2];
    float4 h0 = float4(s0.x, s0.w, s1.z, s2.y);
    float4 h1 = float4(s0.y, s1.x, s1.w, s2.z);
    float4 h2 = float4(s0.z, s1.y, s2.x, s2.w);
    float4 x = *(device const float4 *)(qkv_in + c0);
    float4 acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
    if (do_write) {
        device float4 *cd4 = (device float4 *)(conv_dst + ulong(c0) * 3ul);
        cd4[0] = float4(h1.x, h2.x, x.x, h1.y);
        cd4[1] = float4(h2.y, x.y, h1.z, h2.z);
        cd4[2] = float4(x.z, h1.w, h2.w, x.w);
    }
    return acc / (1.0f + exp(-acc));
}

kernel void mcpo_gdn_conv_rec_dec128_fused(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *w_conv [[buffer(2)]],
    device const float *conv_src [[buffer(3)]],
    device float *conv_dst [[buffer(4)]],
    device const float *bg [[buffer(5)]],
    device half *ssm_state [[buffer(6)]],
    device const float *w_snorm [[buffer(7)]],
    device const float *z [[buffer(8)]],
    device float *gdn_raw [[buffer(9)]],
    device float *gdn_rms [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint tiled = cfg[4];
    float eps = as_type<float>(cfg[5]);
    uint row0 = tgpig.x * 16u;
    uint head = tgpig.y;
    if (head >= hv) return;
    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    bool write_qk = (tgpig.x == 0u) && (tiled ? (head < hk) : ((head % (hv / hk)) == 0u));

    ulong h_st_base = ulong(head) * 16384ul;
    device half4 *s4_0 = (device half4 *)(ssm_state + h_st_base + ulong(row0 + sg) * 128ul);
    float4 ls = float4(s4_0[lane]);

    threadgroup float4 tq[32];
    threadgroup float4 tk[32];
    threadgroup float tv[16];
    threadgroup float sy[4][4];
    if (sg == 0u) {
        float4 sv = gdn_conv4_step(kh * 128u + lane * 4u, qkv_in, w_conv, conv_src, conv_dst, write_qk);
        sv *= rsqrt(simd_sum(dot(sv, sv)) + eps);
        tq[lane] = sv;
    } else if (sg == 1u) {
        float4 sv = gdn_conv4_step((hk + kh) * 128u + lane * 4u, qkv_in, w_conv, conv_src, conv_dst, write_qk);
        sv *= rsqrt(simd_sum(dot(sv, sv)) + eps);
        tk[lane] = sv;
    } else if (sg == 2u) {
        if (tgpig.x == 0u) {
            float4 sv = gdn_conv4_step((2u * hk + head) * 128u + lane * 4u, qkv_in, w_conv, conv_src, conv_dst, true);
            if (lane < 4u) {
                uint o = lane * 4u;
                tv[o + 0u] = sv.x; tv[o + 1u] = sv.y; tv[o + 2u] = sv.z; tv[o + 3u] = sv.w;
            }
        } else if (lane < 4u) {
            float4 sv = gdn_conv4_step((2u * hk + head) * 128u + row0 + lane * 4u, qkv_in, w_conv, conv_src, conv_dst, false);
            uint o = lane * 4u;
            tv[o + 0u] = sv.x; tv[o + 1u] = sv.y; tv[o + 2u] = sv.z; tv[o + 3u] = sv.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float beta = bg[head];
    float g_exp = exp(bg[hv + head]);
    float4 kv = tk[lane];
    float4 qv = tq[lane];
    const float scale = rsqrt(128.0f);

    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint row = row0 + p * 4u + sg;
        device half4 *s4 = (device half4 *)(ssm_state + h_st_base + ulong(row) * 128ul);
        if (p > 0u) ls = float4(s4[lane]);
        float v_r = tv[p * 4u + sg];
        ls *= g_exp;
        float s_k = simd_sum(dot(ls, kv));
        ls = fma(kv, (v_r - s_k) * beta, ls);
        float y = simd_sum(dot(ls, qv)) * scale;
        s4[lane] = half4(ls);
        if (lane == 0u) {
            ulong out_idx = ulong(head) * 128ul + row;
            gdn_raw[out_idx] = y * w_snorm[row] * silu_f(z[out_idx]);
            sy[p][sg] = y * y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        gdn_rms[ulong(head) * 32ul + tgpig.x * 4u + lane] = (sy[lane][0] + sy[lane][1]) + (sy[lane][2] + sy[lane][3]);
    }
}

kernel void mcpo_gdn_rec_dec128_fused(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device half *ssm_state [[buffer(3)]],
    device const float *w_snorm [[buffer(4)]],
    device const float *z [[buffer(5)]],
    device float *gdn_raw [[buffer(6)]],
    device float *gdn_rms [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint tiled = cfg[4];
    uint row0 = tgpig.x * 4u;
    uint row = row0 + sg;
    uint head = tgpig.y;
    uint seq_idx = tgpig.z;
    if (head >= hv) return;
    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    uint qkv_dim = (2u * hk + hv) * 128u;
    uint v_dim = hv * 128u;
    float scale = rsqrt(128.0f);

    device const float *co = conv_out + ulong(seq_idx) * qkv_dim;
    device const float *bgt = bg + ulong(seq_idx) * (2u * hv);
    threadgroup float sy[4];

    ulong st_base = (ulong(seq_idx) * hv + head) * 16384ul + ulong(row) * 128ul;
    device half4 *s4 = (device half4 *)(ssm_state + st_base);
    float4 ls = float4(s4[lane]);
    float beta = bgt[head];
    float g_exp = exp(bgt[hv + head]);
    float v_r = co[(2u * hk + head) * 128u + row];
    float4 kv = ((device const float4 *)(co + (hk + kh) * 128u))[lane];
    float4 qv = ((device const float4 *)(co + kh * 128u))[lane];

    ls *= g_exp;
    float s_k = simd_sum(dot(ls, kv));
    ls = fma(kv, (v_r - s_k) * beta, ls);
    float y = simd_sum(dot(ls, qv)) * scale;
    s4[lane] = half4(ls);
    if (lane == 0u) {
        ulong out_idx = ulong(seq_idx) * v_dim + head * 128u + row;
        float zv = z[out_idx];
        gdn_raw[out_idx] = y * w_snorm[row] * silu_f(zv);
        sy[sg] = y * y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s4v = (sy[0] + sy[1]) + (sy[2] + sy[3]);
        gdn_rms[(ulong(seq_idx) * hv + head) * 32u + tgpig.x] = s4v;
    }
}

kernel void mcpo_gdn_rec_dec128(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device half *ssm_state [[buffer(3)]],
    device float *gdn_raw [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint tiled = cfg[4];
    uint row = tgpig.x * 4u + sg;
    uint head = tgpig.y;
    uint seq_idx = tgpig.z;
    if (row >= 128u || head >= hv) return;
    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    uint qkv_dim = (2u * hk + hv) * 128u;
    uint v_dim = hv * 128u;
    float scale = rsqrt(128.0f);

    ulong st_base = (ulong(seq_idx) * hv + head) * 16384ul + ulong(row) * 128ul;
    device half4 *s4 = (device half4 *)(ssm_state + st_base);
    device const float *co = conv_out + ulong(seq_idx) * qkv_dim;
    device const float *bgt = bg + ulong(seq_idx) * (2u * hv);

    float4 ls = float4(s4[lane]);
    float beta = bgt[head];
    float g_exp = exp(bgt[hv + head]);
    float v_r = co[(2u * hk + head) * 128u + row];
    float4 kv = ((device const float4 *)(co + (hk + kh) * 128u))[lane];
    float4 qv = ((device const float4 *)(co + kh * 128u))[lane];

    ls *= g_exp;
    float s_k = simd_sum(dot(ls, kv));
    ls = fma(kv, (v_r - s_k) * beta, ls);
    float y = simd_sum(dot(ls, qv));
    if (lane == 0u) gdn_raw[ulong(seq_idx) * v_dim + head * 128u + row] = y * scale;
    s4[lane] = half4(ls);
}

kernel void mcpo_gdn_rec_pf128(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device half *ssm_state [[buffer(3)]],
    device float *gdn_raw [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint n_tok = cfg[3];
    uint tiled = cfg[4];
    uint row0 = tgpig.x * 16u;
    uint r = row0 + sg * 4u;
    uint head = tgpig.y;
    uint seq_idx = tgpig.z;
    if (head >= hv) return;
    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    uint qkv_dim = (2u * hk + hv) * 128u;
    uint v_dim = hv * 128u;
    float scale = rsqrt(128.0f);

    ulong st_base = (ulong(seq_idx) * hv + head) * 16384ul + ulong(r) * 128ul;
    device half4 *s0 = (device half4 *)(ssm_state + st_base);
    float4 l0 = float4(s0[lane]);
    float4 l1 = float4(s0[32u + lane]);
    float4 l2 = float4(s0[64u + lane]);
    float4 l3 = float4(s0[96u + lane]);

    threadgroup half4 sq[16][32];
    threadgroup half4 sk[16][32];
    threadgroup float sv[16][16];
    threadgroup float sb_tg[16];
    threadgroup float sg_tg[16];

    for (uint t0 = 0u; t0 < n_tok; t0 += 16u) {
        uint tn = min(16u, n_tok - t0);
        for (uint lt = tid >> 5; lt < tn; lt += 4u) {
            uint li = tid & 31u;
            ulong tidx = ulong(seq_idx) * n_tok + t0 + lt;
            device const float *ct = conv_out + tidx * qkv_dim;
            sq[lt][li] = half4(((device const float4 *)(ct + kh * 128u))[li]);
            sk[lt][li] = half4(((device const float4 *)(ct + (hk + kh) * 128u))[li]);
            if (li < 16u) sv[lt][li] = ct[(2u * hk + head) * 128u + row0 + li];
        }
        if (tid < tn) {
            ulong tidx = ulong(seq_idx) * n_tok + t0 + tid;
            sb_tg[tid] = bg[tidx * (2u * hv) + head];
            sg_tg[tid] = exp(bg[tidx * (2u * hv) + hv + head]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0u; dt < tn; ++dt) {
            float g = sg_tg[dt];
            float b = sb_tg[dt];
            float4 kv = float4(sk[dt][lane]);
            float4 qv = float4(sq[dt][lane]);
            l0 *= g; l1 *= g; l2 *= g; l3 *= g;
            float sk0 = simd_sum(dot(l0, kv));
            float sk1 = simd_sum(dot(l1, kv));
            float sk2 = simd_sum(dot(l2, kv));
            float sk3 = simd_sum(dot(l3, kv));
            float4 va = *(threadgroup const float4 *)(sv[dt] + sg * 4u);
            l0 = fma(kv, (va.x - sk0) * b, l0);
            l1 = fma(kv, (va.y - sk1) * b, l1);
            l2 = fma(kv, (va.z - sk2) * b, l2);
            l3 = fma(kv, (va.w - sk3) * b, l3);
            float y0 = simd_sum(dot(l0, qv));
            float y1 = simd_sum(dot(l1, qv));
            float y2 = simd_sum(dot(l2, qv));
            float y3 = simd_sum(dot(l3, qv));
            if (lane == 0u) {
                ulong tidx = ulong(seq_idx) * n_tok + t0 + dt;
                *(device float4 *)(gdn_raw + tidx * v_dim + head * 128u + r) = float4(y0, y1, y2, y3) * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s0[lane] = half4(l0);
    s0[32u + lane] = half4(l1);
    s0[64u + lane] = half4(l2);
    s0[96u + lane] = half4(l3);
}

kernel void mcpo_gdn_rec_pf128_8r(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device half *ssm_state [[buffer(3)]],
    device float *gdn_raw [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint n_tok = cfg[3];
    uint tiled = cfg[4];
    uint row0 = tgpig.x * 32u;
    uint r = row0 + sg * 8u;
    uint head = tgpig.y;
    uint seq_idx = tgpig.z;
    if (head >= hv) return;
    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    uint qkv_dim = (2u * hk + hv) * 128u;
    uint v_dim = hv * 128u;
    float scale = rsqrt(128.0f);

    ulong st_base = (ulong(seq_idx) * hv + head) * 16384ul + ulong(r) * 128ul;
    device half4 *s0 = (device half4 *)(ssm_state + st_base);
    float4 l0 = float4(s0[lane]);
    float4 l1 = float4(s0[32u + lane]);
    float4 l2 = float4(s0[64u + lane]);
    float4 l3 = float4(s0[96u + lane]);
    float4 l4 = float4(s0[128u + lane]);
    float4 l5 = float4(s0[160u + lane]);
    float4 l6 = float4(s0[192u + lane]);
    float4 l7 = float4(s0[224u + lane]);

    threadgroup half4 sq[32][32];
    threadgroup half4 sk[32][32];
    threadgroup float sv[32][32];
    threadgroup float sb_tg[32];
    threadgroup float sg_tg[32];

    for (uint t0 = 0u; t0 < n_tok; t0 += 32u) {
        uint tn = min(32u, n_tok - t0);
        for (uint lt = tid >> 5; lt < tn; lt += 4u) {
            uint li = tid & 31u;
            ulong tidx = ulong(seq_idx) * n_tok + t0 + lt;
            device const float *ct = conv_out + tidx * qkv_dim;
            sq[lt][li] = half4(((device const float4 *)(ct + kh * 128u))[li]);
            sk[lt][li] = half4(((device const float4 *)(ct + (hk + kh) * 128u))[li]);
            sv[lt][li] = ct[(2u * hk + head) * 128u + row0 + li];
        }
        if (tid < tn) {
            ulong tidx = ulong(seq_idx) * n_tok + t0 + tid;
            sb_tg[tid] = bg[tidx * (2u * hv) + head];
            sg_tg[tid] = exp(bg[tidx * (2u * hv) + hv + head]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0u; dt < tn; ++dt) {
            float g = sg_tg[dt];
            float b = sb_tg[dt];
            float4 kv = float4(sk[dt][lane]);
            float4 qv = float4(sq[dt][lane]);
            l0 *= g; l1 *= g; l2 *= g; l3 *= g;
            l4 *= g; l5 *= g; l6 *= g; l7 *= g;
            float sk0 = simd_sum(dot(l0, kv));
            float sk1 = simd_sum(dot(l1, kv));
            float sk2 = simd_sum(dot(l2, kv));
            float sk3 = simd_sum(dot(l3, kv));
            float sk4 = simd_sum(dot(l4, kv));
            float sk5 = simd_sum(dot(l5, kv));
            float sk6 = simd_sum(dot(l6, kv));
            float sk7 = simd_sum(dot(l7, kv));
            float4 va = *(threadgroup const float4 *)(sv[dt] + sg * 8u);
            float4 vb = *(threadgroup const float4 *)(sv[dt] + sg * 8u + 4u);
            l0 = fma(kv, (va.x - sk0) * b, l0);
            l1 = fma(kv, (va.y - sk1) * b, l1);
            l2 = fma(kv, (va.z - sk2) * b, l2);
            l3 = fma(kv, (va.w - sk3) * b, l3);
            l4 = fma(kv, (vb.x - sk4) * b, l4);
            l5 = fma(kv, (vb.y - sk5) * b, l5);
            l6 = fma(kv, (vb.z - sk6) * b, l6);
            l7 = fma(kv, (vb.w - sk7) * b, l7);
            float y0 = simd_sum(dot(l0, qv));
            float y1 = simd_sum(dot(l1, qv));
            float y2 = simd_sum(dot(l2, qv));
            float y3 = simd_sum(dot(l3, qv));
            float y4 = simd_sum(dot(l4, qv));
            float y5 = simd_sum(dot(l5, qv));
            float y6 = simd_sum(dot(l6, qv));
            float y7 = simd_sum(dot(l7, qv));
            if (lane == 0u) {
                ulong tidx = ulong(seq_idx) * n_tok + t0 + dt;
                device float4 *dst = (device float4 *)(gdn_raw + tidx * v_dim + head * 128u + r);
                dst[0] = float4(y0, y1, y2, y3) * scale;
                dst[1] = float4(y4, y5, y6, y7) * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s0[lane] = half4(l0);
    s0[32u + lane] = half4(l1);
    s0[64u + lane] = half4(l2);
    s0[96u + lane] = half4(l3);
    s0[128u + lane] = half4(l4);
    s0[160u + lane] = half4(l5);
    s0[192u + lane] = half4(l6);
    s0[224u + lane] = half4(l7);
}

kernel void mcpo_gdn_recurrence(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device half *ssm_state [[buffer(3)]],
    device float *gdn_raw [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint sd = cfg[2];
    uint n_tok = cfg[3];
    uint tiled = cfg[4];
    uint qkv_dim = (2u * hk + hv) * sd;
    uint v_dim = hv * sd;
    uint row = tgpig.x * 4u + sg;
    uint head = tgpig.y;
    uint seq_idx = tgpig.z;
    if (row >= sd || head >= hv) return;

    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    float scale = rsqrt(float(sd));
    ulong st_base = (ulong(seq_idx) * hv + head) * sd * sd + ulong(row) * sd;
    uint epl = sd >> 5;

    float ls[4];
    for (uint e = 0u; e < epl; ++e) ls[e] = float(ssm_state[st_base + lane * epl + e]);

    for (uint t = 0u; t < n_tok; ++t) {
        ulong tok_idx = ulong(seq_idx) * n_tok + t;
        device const float *co = conv_out + tok_idx * qkv_dim;
        device const float *bgt = bg + tok_idx * (2u * hv);
        float beta = bgt[head];
        float g_exp = exp(bgt[hv + head]);
        float v_r = co[(2u * hk + head) * sd + row];

        float kv[4];
        float qv[4];
        float s_k = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            uint idx = lane * epl + e;
            ls[e] *= g_exp;
            kv[e] = co[(hk + kh) * sd + idx];
            qv[e] = co[kh * sd + idx];
            s_k += ls[e] * kv[e];
        }
        s_k = simd_sum(s_k);
        float delta = (v_r - s_k) * beta;
        float y = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            ls[e] += kv[e] * delta;
            y += ls[e] * qv[e];
        }
        y = simd_sum(y);
        if (lane == 0u) gdn_raw[tok_idx * v_dim + head * sd + row] = y * scale;
    }

    for (uint e = 0u; e < epl; ++e) ssm_state[st_base + lane * epl + e] = half(ls[e]);
}

kernel void mcpo_gdn_conv_l2_verify(
    constant uint *cfg [[buffer(0)]],
    device const float *qkv_in [[buffer(1)]],
    device const float *w_conv [[buffer(2)]],
    device const float *conv_state [[buffer(3)]],
    device float *v_conv_win [[buffer(4)]],
    device float *v_conv_out [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint sd = cfg[2];
    uint ck = cfg[3];
    float eps = as_type<float>(cfg[4]);
    uint n_tok = cfg[5];
    uint qkv_dim = (2u * hk + hv) * sd;
    uint hist = ck - 1u;
    uint win_stride = hist + n_tok;
    if (head >= 2u * hk + hv) return;

    uint epl = sd >> 5;
    float hbuf[4][3];
    for (uint e = 0u; e < epl; ++e) {
        uint c = head * sd + lane * epl + e;
        for (uint k = 0u; k < hist; ++k) {
            float v = conv_state[ulong(c) * hist + k];
            hbuf[e][k] = v;
            v_conv_win[ulong(c) * win_stride + k] = v;
        }
    }

    for (uint t = 0u; t < n_tok; ++t) {
        device const float *qin = qkv_in + ulong(t) * qkv_dim;
        device float *cout = v_conv_out + ulong(t) * qkv_dim;
        float vals[4];
        float sq = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            uint c = head * sd + lane * epl + e;
            float acc = 0.0f;
            for (uint k = 0u; k < hist; ++k) acc += hbuf[e][k] * w_conv[ulong(c) * ck + k];
            float cur_v = qin[c];
            v_conv_win[ulong(c) * win_stride + hist + t] = cur_v;
            acc += cur_v * w_conv[ulong(c) * ck + hist];
            for (uint k = 0u; k + 1u < hist; ++k) hbuf[e][k] = hbuf[e][k + 1u];
            if (hist > 0u) hbuf[e][hist - 1u] = cur_v;
            float sv = silu_f(acc);
            vals[e] = sv;
            sq += sv * sv;
        }
        if (head < 2u * hk) {
            float inv = rsqrt(simd_sum(sq) + eps);
            for (uint e = 0u; e < epl; ++e) vals[e] *= inv;
        }
        for (uint e = 0u; e < epl; ++e) {
            uint c = head * sd + lane * epl + e;
            cout[c] = vals[e];
        }
    }
}

kernel void mcpo_gdn_rec_verify128(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device const half *ssm_state [[buffer(3)]],
    device float *gdn_raw [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint n_tok = cfg[3];
    uint tiled = cfg[4];
    uint row0 = tgpig.x * 8u;
    uint row = row0 + sg;
    uint head = tgpig.y;
    if (head >= hv) return;
    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    uint qkv_dim = (2u * hk + hv) * 128u;
    uint v_dim = hv * 128u;
    float scale = rsqrt(128.0f);

    ulong st_base = ulong(head) * 16384ul + ulong(row) * 128ul;
    device const half4 *s4 = (device const half4 *)(ssm_state + st_base);
    float4 ls = float4(s4[lane]);

    threadgroup float4 sq[8][32];
    threadgroup float4 sk[8][32];
    threadgroup float sv[8][8];
    threadgroup float sb_tg[8];
    threadgroup float sg_tg[8];

    uint lt = tid >> 5;
    uint li = tid & 31u;
    if (lt < n_tok) {
        device const float *ct = conv_out + ulong(lt) * qkv_dim;
        sq[lt][li] = ((device const float4 *)(ct + kh * 128u))[li];
        sk[lt][li] = ((device const float4 *)(ct + (hk + kh) * 128u))[li];
        if (li < 8u) sv[lt][li] = ct[(2u * hk + head) * 128u + row0 + li];
    }
    if (tid < n_tok) {
        sb_tg[tid] = bg[ulong(tid) * (2u * hv) + head];
        sg_tg[tid] = exp(bg[ulong(tid) * (2u * hv) + hv + head]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dt = 0u; dt < n_tok; ++dt) {
        float v_r = sv[dt][sg];
        float4 kv = sk[dt][lane];
        float4 qv = sq[dt][lane];
        ls *= sg_tg[dt];
        float s_k = simd_sum(dot(ls, kv));
        ls = fma(kv, (v_r - s_k) * sb_tg[dt], ls);
        float y = simd_sum(dot(ls, qv));
        if (lane == 0u) gdn_raw[ulong(dt) * v_dim + head * 128u + row] = y * scale;
        ls = float4(half4(ls));
    }
}

kernel void mcpo_gdn_rec_verify(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device const half *ssm_state [[buffer(3)]],
    device float *gdn_raw [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint sd = cfg[2];
    uint n_tok = cfg[3];
    uint tiled = cfg[4];
    uint qkv_dim = (2u * hk + hv) * sd;
    uint v_dim = hv * sd;
    uint row = tgpig.x * 4u + sg;
    uint head = tgpig.y;
    if (row >= sd || head >= hv) return;

    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    float scale = rsqrt(float(sd));
    ulong st_base = ulong(head) * sd * sd + ulong(row) * sd;
    uint epl = sd >> 5;

    float ls[4];
    for (uint e = 0u; e < epl; ++e) ls[e] = float(ssm_state[st_base + lane * epl + e]);

    for (uint t = 0u; t < n_tok; ++t) {
        device const float *co = conv_out + ulong(t) * qkv_dim;
        device const float *bgt = bg + ulong(t) * (2u * hv);
        float beta = bgt[head];
        float g_exp = exp(bgt[hv + head]);
        float v_r = co[(2u * hk + head) * sd + row];

        float kv[4];
        float qv[4];
        float s_k = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            uint idx = lane * epl + e;
            ls[e] *= g_exp;
            kv[e] = co[(hk + kh) * sd + idx];
            qv[e] = co[kh * sd + idx];
            s_k += ls[e] * kv[e];
        }
        s_k = simd_sum(s_k);
        float delta = (v_r - s_k) * beta;
        float y = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            ls[e] += kv[e] * delta;
            y += ls[e] * qv[e];
            ls[e] = float(half(ls[e]));
        }
        y = simd_sum(y);
        if (lane == 0u) gdn_raw[ulong(t) * v_dim + head * sd + row] = y * scale;
    }
}

kernel void mcpo_gdn_commit_conv_one(
    constant uint *cfg [[buffer(0)]],
    device const float *v_conv_win [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    uint qkv_dim = cfg[0];
    uint hist = cfg[1];
    uint n_tok = cfg[2];
    uint n_commit = cfg[3];
    if (c >= qkv_dim) return;
    uint win_stride = hist + n_tok;
    device const float *src = v_conv_win + ulong(c) * win_stride + n_commit;
    device float *dst = conv_state + ulong(c) * hist;
    for (uint k = 0u; k < hist; ++k) dst[k] = src[k];
}

kernel void mcpo_gdn_commit_ssm_one128(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device half *ssm_state [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint n_commit = cfg[3];
    uint tiled = cfg[4];
    uint row0 = tgpig.x * 8u;
    uint row = row0 + sg;
    uint head = tgpig.y;
    if (head >= hv) return;
    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    uint qkv_dim = (2u * hk + hv) * 128u;

    ulong st_base = ulong(head) * 16384ul + ulong(row) * 128ul;
    device half4 *s4 = (device half4 *)(ssm_state + st_base);
    float4 ls = float4(s4[lane]);

    threadgroup float4 sk[8][32];
    threadgroup float sv[8][8];
    threadgroup float sb_tg[8];
    threadgroup float sg_tg[8];

    uint lt = tid >> 5;
    uint li = tid & 31u;
    if (lt < n_commit) {
        device const float *ct = conv_out + ulong(lt) * qkv_dim;
        sk[lt][li] = ((device const float4 *)(ct + (hk + kh) * 128u))[li];
        if (li < 8u) sv[lt][li] = ct[(2u * hk + head) * 128u + row0 + li];
    }
    if (tid < n_commit) {
        sb_tg[tid] = bg[ulong(tid) * (2u * hv) + head];
        sg_tg[tid] = exp(bg[ulong(tid) * (2u * hv) + hv + head]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dt = 0u; dt < n_commit; ++dt) {
        float v_r = sv[dt][sg];
        float4 kv = sk[dt][lane];
        ls *= sg_tg[dt];
        float s_k = simd_sum(dot(ls, kv));
        ls = fma(kv, (v_r - s_k) * sb_tg[dt], ls);
        ls = float4(half4(ls));
    }
    s4[lane] = half4(ls);
}

kernel void mcpo_gdn_commit_ssm_one(
    constant uint *cfg [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg [[buffer(2)]],
    device half *ssm_state [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hk = cfg[0];
    uint hv = cfg[1];
    uint sd = cfg[2];
    uint n_commit = cfg[3];
    uint tiled = cfg[4];
    uint qkv_dim = (2u * hk + hv) * sd;
    uint row = tgpig.x * 4u + sg;
    uint head = tgpig.y;
    if (row >= sd || head >= hv) return;

    uint kh = tiled ? (head % hk) : (head / (hv / hk));
    ulong st_base = ulong(head) * sd * sd + ulong(row) * sd;
    uint epl = sd >> 5;

    float ls[4];
    for (uint e = 0u; e < epl; ++e) ls[e] = float(ssm_state[st_base + lane * epl + e]);

    for (uint t = 0u; t < n_commit; ++t) {
        device const float *co = conv_out + ulong(t) * qkv_dim;
        device const float *bgt = bg + ulong(t) * (2u * hv);
        float beta = bgt[head];
        float g_exp = exp(bgt[hv + head]);
        float v_r = co[(2u * hk + head) * sd + row];

        float kv[4];
        float s_k = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            uint idx = lane * epl + e;
            ls[e] *= g_exp;
            kv[e] = co[(hk + kh) * sd + idx];
            s_k += ls[e] * kv[e];
        }
        s_k = simd_sum(s_k);
        float delta = (v_r - s_k) * beta;
        for (uint e = 0u; e < epl; ++e) {
            ls[e] += kv[e] * delta;
            ls[e] = float(half(ls[e]));
        }
    }
    for (uint e = 0u; e < epl; ++e) ssm_state[st_base + lane * epl + e] = half(ls[e]);
}

kernel void mcpo_gdn_norm_gated(
    constant uint *cfg [[buffer(0)]],
    device const float *raw [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *z [[buffer(3)]],
    device float *dst [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint hv = cfg[0];
    uint sd = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint head = tgpig.x;
    uint tok = tgpig.y;
    if (head >= hv) return;
    uint v_dim = hv * sd;
    ulong base = ulong(tok) * v_dim + head * sd;
    if (sd == 128u) {
        float4 x = ((device const float4 *)(raw + base))[lane];
        float4 wv = ((device const float4 *)w)[lane];
        float4 zv = ((device const float4 *)(z + base))[lane];
        float inv = rsqrt(simd_sum(dot(x, x)) / 128.0f + eps);
        float4 sz = zv / (1.0f + exp(-zv));
        ((device float4 *)(dst + base))[lane] = (x * inv) * wv * sz;
        return;
    }
    uint epl = sd >> 5;
    float xv[4];
    float ss = 0.0f;
    for (uint e = 0u; e < epl; ++e) {
        uint idx = lane * epl + e;
        xv[e] = raw[base + idx];
        ss += xv[e] * xv[e];
    }
    float inv = rsqrt(simd_sum(ss) / float(sd) + eps);
    for (uint e = 0u; e < epl; ++e) {
        uint idx = lane * epl + e;
        float zv = z[base + idx];
        dst[base + idx] = (xv[e] * inv) * w[idx] * silu_f(zv);
    }
}

kernel void mcpo_qk_norm_rope_kv(
    constant uint *cfg [[buffer(0)]],
    device const float *qfull [[buffer(1)]],
    device const float *k_in [[buffer(2)]],
    device const float *v_in [[buffer(3)]],
    device const float *w_qn [[buffer(4)]],
    device const float *w_kn [[buffer(5)]],
    device float *q_out [[buffer(6)]],
    device half *k_cache [[buffer(7)]],
    device half *v_cache [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_heads = cfg[0];
    uint n_kv_heads = cfg[1];
    uint hd = cfg[2];
    uint rope_dim = cfg[3];
    float rope_theta = as_type<float>(cfg[4]);
    float eps = as_type<float>(cfg[5]);
    uint pos0 = cfg[6];
    uint max_ctx = cfg[7];
    uint n_tok = cfg[8];

    uint h = tgpig.x;
    uint t = tgpig.y;
    uint seq_idx = tgpig.z;
    if (h >= n_heads + n_kv_heads || t >= n_tok) return;

    bool is_k = h >= n_heads;
    uint hh = is_k ? (h - n_heads) : h;
    ulong tok_idx = ulong(seq_idx) * n_tok + t;
    device const float *src = is_k
        ? (k_in + (tok_idx * n_kv_heads + hh) * hd)
        : (qfull + (tok_idx * n_heads + hh) * (2u * hd));
    device const float *wn = is_k ? w_kn : w_qn;

    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 128u) {
        float v = src[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float ps[4];
    if (lane == 0u) ps[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((ps[0] + ps[1]) + (ps[2] + ps[3])) / float(hd) + eps);

    threadgroup float buf[256];
    for (uint i = tid; i < hd; i += 128u) buf[i] = src[i] * inv * wn[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_r = rope_dim >> 1;
    if (tid < half_r) {
        float freq = pow(rope_theta, -2.0f * float(tid) / float(rope_dim));
        float ang = float(pos0 + t) * freq;
        float cs = cos(ang);
        float sn = sin(ang);
        float x0 = buf[tid];
        float x1 = buf[tid + half_r];
        buf[tid] = x0 * cs - x1 * sn;
        buf[tid + half_r] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!is_k) {
        device float *qd = q_out + (tok_idx * n_heads + hh) * hd;
        for (uint i = tid; i < hd; i += 128u) qd[i] = buf[i];
    } else {
        ulong kv_off = ((ulong(seq_idx) * max_ctx + pos0 + t) * n_kv_heads + hh) * hd;
        device const float *vs = v_in + (tok_idx * n_kv_heads + hh) * hd;
        for (uint i = tid; i < hd; i += 128u) {
            k_cache[kv_off + i] = half(buf[i]);
            v_cache[kv_off + i] = half(vs[i]);
        }
    }
}

kernel void mcpo_gqa_decode_splitk(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const half *k_cache [[buffer(2)]],
    device const half *v_cache [[buffer(3)]],
    device float *part_out [[buffer(4)]],
    device float *part_ml [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_heads = cfg[0];
    uint n_kv_heads = cfg[1];
    uint hd = cfg[2];
    uint n_kv = cfg[3];
    uint max_ctx = cfg[4];
    uint n_splits = cfg[5];

    uint h = tgpig.x;
    uint sp = tgpig.y;
    uint seq_idx = tgpig.z;
    if (h >= n_heads || sp >= n_splits) return;
    uint kvh = h / (n_heads / n_kv_heads);
    float scale = rsqrt(float(hd));

    uint chunk = (n_kv + n_splits - 1u) / n_splits;
    uint t0 = sp * chunk;
    uint t1 = min(t0 + chunk, n_kv);

    uint hd4 = hd >> 2;
    bool ok0 = (lane < hd4);
    bool has2 = (hd4 > 32u);
    device const float4 *q4 = (device const float4 *)(q + (ulong(seq_idx) * n_heads + h) * hd);
    float4 q0 = ok0 ? q4[lane] : float4(0.0f);
    float4 q1 = has2 ? q4[lane + 32u] : float4(0.0f);
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);

    float m = -1e30f;
    float l = 0.0f;
    ulong seq_kv_base = ulong(seq_idx) * max_ctx * n_kv_heads * hd;

    for (uint t = t0 + sg; t < t1; t += 4u) {
        ulong off = seq_kv_base + (ulong(t) * n_kv_heads + kvh) * hd;
        device const half4 *k4 = (device const half4 *)(k_cache + off);
        device const half4 *v4 = (device const half4 *)(v_cache + off);
        float d = ok0 ? dot(q0, float4(k4[lane])) : 0.0f;
        if (has2) d += dot(q1, float4(k4[lane + 32u]));
        float s = simd_sum(d) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        if (ok0) a0 = fma(a0, alpha, p * float4(v4[lane]));
        if (has2) a1 = fma(a1, alpha, p * float4(v4[lane + 32u]));
        m = m_new;
    }

    threadgroup float tm[4], tl[4];
    threadgroup float4 ta0[4][32], ta1[4][32];
    if (lane == 0u) { tm[sg] = m; tl[sg] = l; }
    ta0[sg][lane] = a0;
    if (has2) ta1[sg][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o0 += ta0[s][lane] * w;
            if (has2) o1 += ta1[s][lane] * w;
        }
        ulong pidx = (ulong(seq_idx) * n_heads + h) * n_splits + sp;
        if (lane == 0u) {
            part_ml[pidx * 2u] = mg;
            part_ml[pidx * 2u + 1u] = ltot;
        }
        device float4 *po = (device float4 *)(part_out + pidx * hd);
        if (ok0) po[lane] = o0;
        if (has2) po[lane + 32u] = o1;
    }
}

kernel void mcpo_gqa_combine_gate(
    constant uint *cfg [[buffer(0)]],
    device const float *part_out [[buffer(1)]],
    device const float *part_ml [[buffer(2)]],
    device const float *qfull [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_heads = cfg[0];
    uint hd = cfg[2];
    uint n_splits = cfg[5];
    uint h = tgpig.x;
    uint seq_idx = tgpig.y;
    if (h >= n_heads) return;

    ulong base_p = (ulong(seq_idx) * n_heads + h) * n_splits;
    float mg = -1e30f;
    for (uint s = 0u; s < n_splits; ++s) {
        if (part_ml[(base_p + s) * 2u + 1u] > 0.0f) mg = max(mg, part_ml[(base_p + s) * 2u]);
    }
    uint hd4 = hd >> 2;
    bool ok0 = (lane < hd4);
    bool has2 = (hd4 > 32u);
    float ltot = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint s = 0u; s < n_splits; ++s) {
        float ls = part_ml[(base_p + s) * 2u + 1u];
        if (ls <= 0.0f) continue;
        float w = exp(part_ml[(base_p + s) * 2u] - mg);
        ltot += ls * w;
        device const float4 *po = (device const float4 *)(part_out + (base_p + s) * hd);
        if (ok0) o0 += po[lane] * w;
        if (has2) o1 += po[lane + 32u] * w;
    }
    float inv_l = ltot > 0.0f ? (1.0f / ltot) : 0.0f;
    device const float4 *g4 = (device const float4 *)(qfull + (ulong(seq_idx) * n_heads + h) * (2u * hd) + hd);
    device float4 *dst = (device float4 *)(out + (ulong(seq_idx) * n_heads + h) * hd);
    if (ok0) dst[lane] = (o0 * inv_l) * (1.0f / (1.0f + exp(-g4[lane])));
    if (has2) dst[lane + 32u] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g4[lane + 32u])));
}

template <uint NSG>
kernel void mcpo_gqa_decode_1split_gate_256_t(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const float *qfull [[buffer(2)]],
    device const half *k_cache [[buffer(3)]],
    device const half *v_cache [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_heads = cfg[0];
    uint n_kv_heads = cfg[1];
    uint n_kv = cfg[3];
    uint max_ctx = cfg[4];

    uint h = tgpig.x;
    uint seq_idx = tgpig.y;
    if (h >= n_heads) return;
    uint kvh = h / (n_heads / n_kv_heads);
    const float scale = 0.0625f;

    device const float4 *q4 = (device const float4 *)(q + (ulong(seq_idx) * n_heads + h) * 256ul);
    float4 q0 = q4[lane];
    float4 q1 = q4[lane + 32u];
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);

    float m = -1e30f;
    float l = 0.0f;
    ulong seq_kv_base = ulong(seq_idx) * max_ctx * n_kv_heads * 256ul;

    for (uint t = sg; t < n_kv; t += NSG) {
        ulong off = seq_kv_base + (ulong(t) * n_kv_heads + kvh) * 256ul;
        device const half4 *k4 = (device const half4 *)(k_cache + off);
        device const half4 *v4 = (device const half4 *)(v_cache + off);
        float d = dot(q0, float4(k4[lane])) + dot(q1, float4(k4[lane + 32u]));
        float s = simd_sum(d) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        a0 = fma(a0, alpha, p * float4(v4[lane]));
        a1 = fma(a1, alpha, p * float4(v4[lane + 32u]));
        m = m_new;
    }

    threadgroup float tm[NSG], tl[NSG];
    threadgroup float4 ta0[NSG][32], ta1[NSG][32];
    if (lane == 0u) { tm[sg] = m; tl[sg] = l; }
    ta0[sg][lane] = a0;
    ta1[sg][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = tm[0];
        #pragma unroll
        for (uint s = 1u; s < NSG; ++s) mg = max(mg, tm[s]);
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < NSG; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o0 += ta0[s][lane] * w;
            o1 += ta1[s][lane] * w;
        }
        float inv_l = ltot > 0.0f ? (1.0f / ltot) : 0.0f;
        device const float4 *g4 = (device const float4 *)(qfull + (ulong(seq_idx) * n_heads + h) * 512ul + 256ul);
        device float4 *dst = (device float4 *)(out + (ulong(seq_idx) * n_heads + h) * 256ul);
        dst[lane] = (o0 * inv_l) * (1.0f / (1.0f + exp(-g4[lane])));
        dst[lane + 32u] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g4[lane + 32u])));
    }
}
template [[host_name("mcpo_gqa_1s_256_8sg")]] kernel void mcpo_gqa_decode_1split_gate_256_t<8u>(constant uint*, device const float*, device const float*, device const half*, device const half*, device float*, uint2, ushort, ushort);
template [[host_name("mcpo_gqa_1s_256_16sg")]] kernel void mcpo_gqa_decode_1split_gate_256_t<16u>(constant uint*, device const float*, device const float*, device const half*, device const half*, device float*, uint2, ushort, ushort);

template <uint NSG>
kernel void mcpo_gqa_qk_1s_256_t(
    constant uint *cfg [[buffer(0)]],
    device const float *qfull [[buffer(1)]],
    device const float *k_in [[buffer(2)]],
    device const float *v_in [[buffer(3)]],
    device const float *w_qn [[buffer(4)]],
    device const float *w_kn [[buffer(5)]],
    device half *k_cache [[buffer(6)]],
    device half *v_cache [[buffer(7)]],
    device float *out [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_heads = cfg[0];
    uint n_kv_heads = cfg[1];
    uint n_kv = cfg[2];
    uint max_ctx = cfg[3];
    uint rope_dim = cfg[4];
    float rope_theta = as_type<float>(cfg[5]);
    float eps = as_type<float>(cfg[6]);
    uint pos0 = cfg[7];

    uint h = tgpig.x;
    uint seq_idx = tgpig.y;
    if (h >= n_heads) return;
    uint group = n_heads / n_kv_heads;
    uint kvh = h / group;
    bool write_kv = (h == kvh * group);
    const float scale = 0.0625f;

    device const float *qsrc = qfull + (ulong(seq_idx) * n_heads + h) * 512ul;
    device const float *ksrc = k_in + (ulong(seq_idx) * n_kv_heads + kvh) * 256ul;
    device const float *vsrc = v_in + (ulong(seq_idx) * n_kv_heads + kvh) * 256ul;

    threadgroup float tq[256];
    threadgroup float tk[256];
    threadgroup float ps_q[4];
    threadgroup float ps_k[4];

    float qv0 = 0.0f, qv1 = 0.0f;
    float kv0 = 0.0f, kv1 = 0.0f;
    if (sg < 4u) {
        uint t128 = sg * 32u + lane;
        qv0 = qsrc[t128];
        qv1 = qsrc[t128 + 128u];
        float ss = simd_sum(qv0 * qv0 + qv1 * qv1);
        if (lane == 0u) ps_q[sg] = ss;
    } else if (sg < 8u) {
        uint t128 = (sg - 4u) * 32u + lane;
        kv0 = ksrc[t128];
        kv1 = ksrc[t128 + 128u];
        float ss = simd_sum(kv0 * kv0 + kv1 * kv1);
        if (lane == 0u) ps_k[sg - 4u] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        uint t128 = sg * 32u + lane;
        float inv_q = rsqrt(((ps_q[0] + ps_q[1]) + (ps_q[2] + ps_q[3])) / 256.0f + eps);
        tq[t128] = qv0 * inv_q * w_qn[t128];
        tq[t128 + 128u] = qv1 * inv_q * w_qn[t128 + 128u];
    } else if (sg < 8u) {
        uint t128 = (sg - 4u) * 32u + lane;
        float inv_k = rsqrt(((ps_k[0] + ps_k[1]) + (ps_k[2] + ps_k[3])) / 256.0f + eps);
        tk[t128] = kv0 * inv_k * w_kn[t128];
        tk[t128 + 128u] = kv1 * inv_k * w_kn[t128 + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_r = rope_dim >> 1;
    if (sg < 4u) {
        uint t128 = sg * 32u + lane;
        if (t128 < half_r) {
            float freq = pow(rope_theta, -2.0f * float(t128) / float(rope_dim));
            float ang = float(pos0) * freq;
            float cs = cos(ang);
            float sn = sin(ang);
            float x0 = tq[t128];
            float x1 = tq[t128 + half_r];
            tq[t128] = x0 * cs - x1 * sn;
            tq[t128 + half_r] = x0 * sn + x1 * cs;
        }
    } else if (sg < 8u) {
        uint t128 = (sg - 4u) * 32u + lane;
        if (t128 < half_r) {
            float freq = pow(rope_theta, -2.0f * float(t128) / float(rope_dim));
            float ang = float(pos0) * freq;
            float cs = cos(ang);
            float sn = sin(ang);
            float x0 = tk[t128];
            float x1 = tk[t128 + half_r];
            tk[t128] = x0 * cs - x1 * sn;
            tk[t128 + half_r] = x0 * sn + x1 * cs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong seq_kv_base = ulong(seq_idx) * max_ctx * n_kv_heads * 256ul;
    if (write_kv && sg >= 4u && sg < 8u) {
        uint t128 = (sg - 4u) * 32u + lane;
        ulong kv_off = seq_kv_base + (ulong(pos0) * n_kv_heads + kvh) * 256ul;
        k_cache[kv_off + t128] = half(tk[t128]);
        k_cache[kv_off + t128 + 128u] = half(tk[t128 + 128u]);
        v_cache[kv_off + t128] = half(vsrc[t128]);
        v_cache[kv_off + t128 + 128u] = half(vsrc[t128 + 128u]);
    }

    float4 q0 = ((threadgroup const float4 *)tq)[lane];
    float4 q1 = ((threadgroup const float4 *)tq)[lane + 32u];
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);

    float m = -1e30f;
    float l = 0.0f;

    for (uint t = sg; t < pos0; t += NSG) {
        ulong off = seq_kv_base + (ulong(t) * n_kv_heads + kvh) * 256ul;
        device const half4 *k4 = (device const half4 *)(k_cache + off);
        device const half4 *v4 = (device const half4 *)(v_cache + off);
        float d = dot(q0, float4(k4[lane])) + dot(q1, float4(k4[lane + 32u]));
        float s = simd_sum(d) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        a0 = fma(a0, alpha, p * float4(v4[lane]));
        a1 = fma(a1, alpha, p * float4(v4[lane + 32u]));
        m = m_new;
    }
    if (sg == (pos0 & (NSG - 1u)) && pos0 < n_kv) {
        float4 k0 = float4(half4(((threadgroup const float4 *)tk)[lane]));
        float4 k1 = float4(half4(((threadgroup const float4 *)tk)[lane + 32u]));
        device const float4 *vs4 = (device const float4 *)vsrc;
        float4 v0 = float4(half4(vs4[lane]));
        float4 v1 = float4(half4(vs4[lane + 32u]));
        float d = dot(q0, k0) + dot(q1, k1);
        float s = simd_sum(d) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        a0 = fma(a0, alpha, p * v0);
        a1 = fma(a1, alpha, p * v1);
        m = m_new;
    }

    threadgroup float tm[NSG], tl[NSG];
    threadgroup float4 ta0[NSG][32], ta1[NSG][32];
    if (lane == 0u) { tm[sg] = m; tl[sg] = l; }
    ta0[sg][lane] = a0;
    ta1[sg][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = tm[0];
        #pragma unroll
        for (uint s = 1u; s < NSG; ++s) mg = max(mg, tm[s]);
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < NSG; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o0 += ta0[s][lane] * w;
            o1 += ta1[s][lane] * w;
        }
        float inv_l = ltot > 0.0f ? (1.0f / ltot) : 0.0f;
        device const float4 *g4 = (device const float4 *)(qsrc + 256ul);
        device float4 *dst = (device float4 *)(out + (ulong(seq_idx) * n_heads + h) * 256ul);
        dst[lane] = (o0 * inv_l) * (1.0f / (1.0f + exp(-g4[lane])));
        dst[lane + 32u] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g4[lane + 32u])));
    }
}
template [[host_name("mcpo_gqa_qk_1s_256_8sg")]] kernel void mcpo_gqa_qk_1s_256_t<8u>(constant uint*, device const float*, device const float*, device const float*, device const float*, device const float*, device half*, device half*, device float*, uint2, ushort, ushort);
template [[host_name("mcpo_gqa_qk_1s_256_16sg")]] kernel void mcpo_gqa_qk_1s_256_t<16u>(constant uint*, device const float*, device const float*, device const float*, device const float*, device const float*, device half*, device half*, device float*, uint2, ushort, ushort);

kernel void mcpo_gqa_decode_1split_gate(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const float *qfull [[buffer(2)]],
    device const half *k_cache [[buffer(3)]],
    device const half *v_cache [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_heads = cfg[0];
    uint n_kv_heads = cfg[1];
    uint hd = cfg[2];
    uint n_kv = cfg[3];
    uint max_ctx = cfg[4];

    uint h = tgpig.x;
    uint seq_idx = tgpig.y;
    if (h >= n_heads) return;
    uint kvh = h / (n_heads / n_kv_heads);
    float scale = rsqrt(float(hd));

    uint hd4 = hd >> 2;
    bool ok0 = (lane < hd4);
    bool has2 = (hd4 > 32u);
    device const float4 *q4 = (device const float4 *)(q + (ulong(seq_idx) * n_heads + h) * hd);
    float4 q0 = ok0 ? q4[lane] : float4(0.0f);
    float4 q1 = has2 ? q4[lane + 32u] : float4(0.0f);
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);

    float m = -1e30f;
    float l = 0.0f;
    ulong seq_kv_base = ulong(seq_idx) * max_ctx * n_kv_heads * hd;

    for (uint t = sg; t < n_kv; t += 8u) {
        ulong off = seq_kv_base + (ulong(t) * n_kv_heads + kvh) * hd;
        device const half4 *k4 = (device const half4 *)(k_cache + off);
        device const half4 *v4 = (device const half4 *)(v_cache + off);
        float d = ok0 ? dot(q0, float4(k4[lane])) : 0.0f;
        if (has2) d += dot(q1, float4(k4[lane + 32u]));
        float s = simd_sum(d) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        if (ok0) a0 = fma(a0, alpha, p * float4(v4[lane]));
        if (has2) a1 = fma(a1, alpha, p * float4(v4[lane + 32u]));
        m = m_new;
    }

    threadgroup float tm[8], tl[8];
    threadgroup float4 ta0[8][32], ta1[8][32];
    if (lane == 0u) { tm[sg] = m; tl[sg] = l; }
    ta0[sg][lane] = a0;
    if (has2) ta1[sg][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg0 = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float mg1 = max(max(tm[4], tm[5]), max(tm[6], tm[7]));
        float mg = max(mg0, mg1);
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o0 += ta0[s][lane] * w;
            if (has2) o1 += ta1[s][lane] * w;
        }
        float inv_l = ltot > 0.0f ? (1.0f / ltot) : 0.0f;
        device const float4 *g4 = (device const float4 *)(qfull + (ulong(seq_idx) * n_heads + h) * (2u * hd) + hd);
        device float4 *dst = (device float4 *)(out + (ulong(seq_idx) * n_heads + h) * hd);
        if (ok0) dst[lane] = (o0 * inv_l) * (1.0f / (1.0f + exp(-g4[lane])));
        if (has2) dst[lane + 32u] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g4[lane + 32u])));
    }
}

kernel void mcpo_gqa_prefill_gate(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const float *qfull [[buffer(2)]],
    device const half *k_cache [[buffer(3)]],
    device const half *v_cache [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_heads = cfg[0];
    uint n_kv_heads = cfg[1];
    uint hd = cfg[2];
    uint pos0 = cfg[3];
    uint max_ctx = cfg[4];
    uint n_tok = cfg[5];

    uint h = tgpig.x;
    uint t_q = tgpig.y;
    uint seq_idx = tgpig.z;
    if (h >= n_heads || t_q >= n_tok) return;

    uint kvh = h / (n_heads / n_kv_heads);
    uint n_kv = pos0 + t_q + 1u;
    float scale = rsqrt(float(hd));
    uint hd4 = hd >> 2;
    uint epl4 = hd4 >> 5;

    ulong tok_idx = ulong(seq_idx) * n_tok + t_q;
    device const float4 *q4 = (device const float4 *)(q + (tok_idx * n_heads + h) * hd);
    float4 qv[2], acc[2];
    for (uint e = 0u; e < epl4; ++e) {
        qv[e] = q4[lane + e * 32u];
        acc[e] = float4(0.0f);
    }

    float m = -1e30f;
    float l = 0.0f;
    ulong seq_kv_base = ulong(seq_idx) * max_ctx * n_kv_heads * hd;

    for (uint t = sg; t < n_kv; t += 4u) {
        ulong off = seq_kv_base + (ulong(t) * n_kv_heads + kvh) * hd;
        device const half4 *k4 = (device const half4 *)(k_cache + off);
        device const half4 *v4 = (device const half4 *)(v_cache + off);
        float d = 0.0f;
        for (uint e = 0u; e < epl4; ++e) d += dot(qv[e], float4(k4[lane + e * 32u]));
        float s = simd_sum(d) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        for (uint e = 0u; e < epl4; ++e) acc[e] = acc[e] * alpha + p * float4(v4[lane + e * 32u]);
        m = m_new;
    }

    threadgroup float tm[4], tl[4];
    threadgroup float4 ta0[4][32], ta1[4][32];
    if (lane == 0u) { tm[sg] = m; tl[sg] = l; }
    ta0[sg][lane] = acc[0];
    if (epl4 > 1u) ta1[sg][lane] = acc[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o0 += ta0[s][lane] * w;
            if (epl4 > 1u) o1 += ta1[s][lane] * w;
        }
        float inv_l = 1.0f / ltot;
        device const float4 *g4 = (device const float4 *)(qfull + (tok_idx * n_heads + h) * (2u * hd) + hd);
        device float4 *dst = (device float4 *)(out + (tok_idx * n_heads + h) * hd);
        dst[lane] = (o0 * inv_l) * (1.0f / (1.0f + exp(-g4[lane])));
        if (epl4 > 1u) dst[lane + 32u] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g4[lane + 32u])));
    }
}

kernel void mcpo_pf_gqa_8h_m3(
    constant uint *cfg [[buffer(0)]],
    device const float4 *q [[buffer(1)]],
    device const float4 *qfull [[buffer(2)]],
    device const half4 *k_cache [[buffer(3)]],
    device const half4 *v_cache [[buffer(4)]],
    device float4 *out [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[3];
    uint max_ctx = cfg[4];
    uint M = cfg[5];
    uint kvh = tgpig.x;
    uint tok0 = tgpig.y * 2u;
    uint seq_idx = tgpig.z;
    uint nt_q = min(2u, M - tok0);
    uint max_pos = pos0 + tok0 + nt_q - 1u;
    const float scale = 1.0f / 16.0f;
    ulong seq_kv_off = ulong(seq_idx) * max_ctx * 2u * 64u;

    threadgroup float4 smem_qkv[1024];
    threadgroup half *sq = (threadgroup half *)smem_qkv;
    threadgroup half *skv = sq + 16u * 256u;
    threadgroup float s_part[4 * 16 * 16];
    threadgroup half p_mat[16 * 16];
    threadgroup float row_m[16];
    threadgroup float row_l[16];
    threadgroup float row_alpha[16];

    {
        uint qr = tid >> 3;
        uint qc = (tid & 7u) * 8u;
        uint qt = qr >> 3;
        uint h = kvh * 8u + (qr & 7u);
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq + qr * 256u + qc * 4u);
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

    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint d_sg = simd * 64u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 <= max_pos; t0 += 16u) {
        uint tn = min(16u, max_pos + 1u - t0);
        {
            uint kt = tid >> 3;
            uint kc = (tid & 7u) * 8u;
            threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 256u + kc * 4u);
            if (kt < tn) {
                device const half4 *kp = k_cache + seq_kv_off + (ulong(t0 + kt) * 2u + kvh) * 64u + kc;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = kp[j];
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0u; dd < 64u; dd += 8u) {
            simdgroup_half8x8 qa0, qa1, kb0, kb1;
            simdgroup_load(qa0, &sq[0u * 256u + d_sg + dd], 256u);
            simdgroup_load(qa1, &sq[8u * 256u + d_sg + dd], 256u);
            simdgroup_load(kb0, &skv[0u * 256u + d_sg + dd], 256u, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8u * 256u + d_sg + dd], 256u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms00, qa0, kb0, ms00);
            simdgroup_multiply_accumulate(ms01, qa0, kb1, ms01);
            simdgroup_multiply_accumulate(ms10, qa1, kb0, ms10);
            simdgroup_multiply_accumulate(ms11, qa1, kb1, ms11);
        }
        threadgroup float *sp_my = s_part + simd * 256u;
        simdgroup_store(ms00, sp_my + 0u, 16u);
        simdgroup_store(ms01, sp_my + 8u, 16u);
        simdgroup_store(ms10, sp_my + 8u * 16u, 16u);
        simdgroup_store(ms11, sp_my + 8u * 16u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint kt = tid >> 3;
            uint kc = (tid & 7u) * 8u;
            threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 256u + kc * 4u);
            if (kt < tn) {
                device const half4 *vp = v_cache + seq_kv_off + (ulong(t0 + kt) * 2u + kvh) * 64u + kc;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = vp[j];
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(0.0h);
            }
        }
        {
            uint r = tid >> 3;
            uint c0 = (tid & 7u) * 2u;
            uint qt = r >> 3;
            uint lim_pos = pos0 + tok0 + qt;
            uint idx0 = r * 16u + c0;
            float v0 = (c0 < tn && qt < nt_q && (t0 + c0) <= lim_pos)
                     ? ((s_part[idx0] + s_part[256u + idx0]) + (s_part[512u + idx0] + s_part[768u + idx0])) * scale
                     : -1e30f;
            float v1 = (c0 + 1u < tn && qt < nt_q && (t0 + c0 + 1u) <= lim_pos)
                     ? ((s_part[idx0 + 1u] + s_part[256u + idx0 + 1u]) + (s_part[512u + idx0 + 1u] + s_part[768u + idx0 + 1u])) * scale
                     : -1e30f;
            float rm = max(v0, v1);
            rm = max(rm, simd_shuffle_xor(rm, 4));
            rm = max(rm, simd_shuffle_xor(rm, 2));
            rm = max(rm, simd_shuffle_xor(rm, 1));
            float old_m = row_m[r], old_l = row_l[r];
            float rmax = max(old_m, rm);
            float alpha = (old_l > 0.0f) ? exp(old_m - rmax) : 0.0f;
            float p0 = (v0 > -1e20f) ? exp(v0 - rmax) : 0.0f;
            float p1 = (v1 > -1e20f) ? exp(v1 - rmax) : 0.0f;
            p_mat[idx0] = half(p0);
            p_mat[idx0 + 1u] = half(p1);
            float ls = p0 + p1;
            ls += simd_shuffle_xor(ls, 4);
            ls += simd_shuffle_xor(ls, 2);
            ls += simd_shuffle_xor(ls, 1);
            if ((tid & 7u) == 0u) {
                row_m[r] = rmax;
                row_l[r] = old_l * alpha + ls;
                row_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 > 0u) {
            ushort rl = mma_fm(lane);
            float a0 = row_alpha[rl];
            float a1 = row_alpha[8u + rl];
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                mo[d].thread_elements()[0] *= a0;
                mo[d].thread_elements()[1] *= a0;
                mo[8u + d].thread_elements()[0] *= a1;
                mo[8u + d].thread_elements()[1] *= a1;
            }
        }
        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_half8x8 pa0, pa1;
            simdgroup_load(pa0, &p_mat[0u * 16u + kk], 16u);
            simdgroup_load(pa1, &p_mat[8u * 16u + kk], 16u);
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &skv[kk * 256u + d_sg + d * 8u], 256u);
                simdgroup_multiply_accumulate(mo[d], pa0, vb, mo[d]);
                simdgroup_multiply_accumulate(mo[8u + d], pa1, vb, mo[8u + d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *so = (threadgroup float *)sq;
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        simdgroup_store(mo[d], so + 0u * 256u + d_sg + d * 8u, 256u);
        simdgroup_store(mo[8u + d], so + 8u * 256u + d_sg + d * 8u, 256u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint qr = tid >> 3;
    uint qc = (tid & 7u) * 8u;
    uint qt = qr >> 3;
    if (qt < nt_q) {
        uint h = kvh * 8u + (qr & 7u);
        float inv_l = 1.0f / row_l[qr];
        ulong tidx = ulong(seq_idx) * M + tok0 + qt;
        device const float4 *g4 = qfull + tidx * 2048u + h * 128u + 64u + qc;
        device float4 *dst = out + tidx * 1024u + h * 64u + qc;
        threadgroup const float4 *sp4 = (threadgroup const float4 *)(so + qr * 256u + qc * 4u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            dst[j] = (sp4[j] * inv_l) * (1.0f / (1.0f + exp(-g4[j])));
        }
    }
}

kernel void mcpo_router_gemv_f16_m1_rms(
    constant uint *cfg [[buffer(0)]],
    device const half *w_all [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *w_norm [[buffer(3)]],
    device float *r_logits [[buffer(4)]],
    device float *xn_out [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_exp = cfg[0];
    uint dim = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint row = tg_id;
    if (row > n_exp) return;
    uint d4 = dim >> 2;
    device const half4 *wr = (device const half4 *)(w_all + ulong(row) * dim);
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *wn4 = (device const float4 *)w_norm;
    float ss0 = 0.0f, ss1 = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint i = lane;
    for (; i + 32u < d4; i += 64u) {
        float4 xv0 = x4[i];
        float4 xv1 = x4[i + 32u];
        ss0 += dot(xv0, xv0);
        ss1 += dot(xv1, xv1);
        acc0 += dot(float4(wr[i]), xv0 * wn4[i]);
        acc1 += dot(float4(wr[i + 32u]), xv1 * wn4[i + 32u]);
    }
    if (i < d4) {
        float4 xv0 = x4[i];
        ss0 += dot(xv0, xv0);
        acc0 += dot(float4(wr[i]), xv0 * wn4[i]);
    }
    float inv = rsqrt(simd_sum(ss0 + ss1) / float(dim) + eps);
    float s = simd_sum(acc0 + acc1) * inv;
    if (lane == 0u) r_logits[row] = s;
    if (row == 0u) {
        device float4 *o4 = (device float4 *)xn_out;
        for (uint j = lane; j < d4; j += 32u) {
            o4[j] = x4[j] * inv * wn4[j];
        }
    }
}

kernel void mcpo_router_gemv_f16_m1_rms_sk4(
    constant uint *cfg [[buffer(0)]],
    device const half *w_all [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *w_norm [[buffer(3)]],
    device float *r_logits [[buffer(4)]],
    device float *xn_out [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_exp = cfg[0];
    uint dim = cfg[1];
    float eps = as_type<float>(cfg[2]);
    uint row = tg_id;
    if (row > n_exp) return;
    uint d4 = dim >> 2;
    uint tid = sg * 32u + lane;
    device const half4 *wr = (device const half4 *)(w_all + ulong(row) * dim);
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *wn4 = (device const float4 *)w_norm;
    float ss = 0.0f;
    float acc = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        float4 xv = x4[i];
        ss += dot(xv, xv);
        acc += dot(float4(wr[i]), xv * wn4[i]);
    }
    ss = simd_sum(ss);
    acc = simd_sum(acc);
    threadgroup float pss[4];
    threadgroup float pacc[4];
    if (lane == 0u) { pss[sg] = ss; pacc[sg] = acc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((pss[0] + pss[1]) + (pss[2] + pss[3])) / float(dim) + eps);
    if (sg == 0u && lane == 0u) {
        r_logits[row] = ((pacc[0] + pacc[1]) + (pacc[2] + pacc[3])) * inv;
    }
    if (row == 0u) {
        device float4 *o4 = (device float4 *)xn_out;
        for (uint i = tid; i < d4; i += 128u) {
            o4[i] = x4[i] * inv * wn4[i];
        }
    }
}

kernel void mcpo_router_gemv_f16_m1(
    constant uint *cfg [[buffer(0)]],
    device const half *w_all [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *r_logits [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_exp = cfg[0];
    uint dim = cfg[1];
    uint row = tg_id;
    if (row > n_exp) return;
    uint d4 = dim >> 2;
    device const half4 *wr = (device const half4 *)(w_all + ulong(row) * dim);
    device const float4 *x4 = (device const float4 *)x;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint i = lane;
    for (; i + 32u < d4; i += 64u) {
        acc0 += dot(float4(wr[i]), x4[i]);
        acc1 += dot(float4(wr[i + 32u]), x4[i + 32u]);
    }
    if (i < d4) acc0 += dot(float4(wr[i]), x4[i]);
    float s = simd_sum(acc0 + acc1);
    if (lane == 0u) r_logits[row] = s;
}

kernel void mcpo_router_gemv_f16(
    constant uint *cfg [[buffer(0)]],
    device const half *w_all [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *r_logits [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_exp = cfg[0];
    uint dim = cfg[1];
    uint M = cfg[2];
    uint row = tg_id * 4u + sg;
    if (row > n_exp) return;
    uint d4 = dim >> 2;
    device const half4 *wr = (device const half4 *)(w_all + ulong(row) * dim);
    device const float4 *x4 = (device const float4 *)x;

    float acc[8];
    for (uint t = 0u; t < M; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 wv = float4(wr[i]);
        for (uint t = 0u; t < M; ++t) acc[t] += dot(wv, x4[ulong(t) * d4 + i]);
    }
    for (uint t = 0u; t < M; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) r_logits[ulong(t) * (n_exp + 1u) + row] = s;
    }
}

static inline int mcpo_router_select_slot(
    device const float *rl, uint n_exp, uint topk, uint want_slot,
    bool write_all, device int *id_dst, device float *w_dst, ushort lane)
{
    float v0 = (lane +   0u < n_exp) ? rl[lane +   0u] : -1e30f;
    float v1 = (lane +  32u < n_exp) ? rl[lane +  32u] : -1e30f;
    float v2 = (lane +  64u < n_exp) ? rl[lane +  64u] : -1e30f;
    float v3 = (lane +  96u < n_exp) ? rl[lane +  96u] : -1e30f;
    float v4 = (lane + 128u < n_exp) ? rl[lane + 128u] : -1e30f;
    float v5 = (lane + 160u < n_exp) ? rl[lane + 160u] : -1e30f;
    float v6 = (lane + 192u < n_exp) ? rl[lane + 192u] : -1e30f;
    float v7 = (lane + 224u < n_exp) ? rl[lane + 224u] : -1e30f;

    float mx = simd_max(max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7))));
    v0 = (lane +   0u < n_exp) ? exp(v0 - mx) : 0.0f;
    v1 = (lane +  32u < n_exp) ? exp(v1 - mx) : 0.0f;
    v2 = (lane +  64u < n_exp) ? exp(v2 - mx) : 0.0f;
    v3 = (lane +  96u < n_exp) ? exp(v3 - mx) : 0.0f;
    v4 = (lane + 128u < n_exp) ? exp(v4 - mx) : 0.0f;
    v5 = (lane + 160u < n_exp) ? exp(v5 - mx) : 0.0f;
    v6 = (lane + 192u < n_exp) ? exp(v6 - mx) : 0.0f;
    v7 = (lane + 224u < n_exp) ? exp(v7 - mx) : 0.0f;
    float inv_tot = 1.0f / simd_sum(((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)));
    v0 = (lane +   0u < n_exp) ? (v0 * inv_tot) : -2.0f;
    v1 = (lane +  32u < n_exp) ? (v1 * inv_tot) : -2.0f;
    v2 = (lane +  64u < n_exp) ? (v2 * inv_tot) : -2.0f;
    v3 = (lane +  96u < n_exp) ? (v3 * inv_tot) : -2.0f;
    v4 = (lane + 128u < n_exp) ? (v4 * inv_tot) : -2.0f;
    v5 = (lane + 160u < n_exp) ? (v5 * inv_tot) : -2.0f;
    v6 = (lane + 192u < n_exp) ? (v6 * inv_tot) : -2.0f;
    v7 = (lane + 224u < n_exp) ? (v7 * inv_tot) : -2.0f;

    uint n_iter = write_all ? topk : (want_slot + 1u);
    float wsum = 0.0f;
    int res_id = 0;
    for (uint k = 0u; k < n_iter; ++k) {
        float bv = v0; int bi = int(lane + 0u);
        if (v1 > bv) { bv = v1; bi = int(lane +  32u); }
        if (v2 > bv) { bv = v2; bi = int(lane +  64u); }
        if (v3 > bv) { bv = v3; bi = int(lane +  96u); }
        if (v4 > bv) { bv = v4; bi = int(lane + 128u); }
        if (v5 > bv) { bv = v5; bi = int(lane + 160u); }
        if (v6 > bv) { bv = v6; bi = int(lane + 192u); }
        if (v7 > bv) { bv = v7; bi = int(lane + 224u); }
        float smx = simd_max(bv);
        uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
        int wi = simd_broadcast(bi, wl);
        float wv = simd_broadcast(bv, wl);
        if (k == want_slot) res_id = wi;
        if (write_all && lane == 0u) {
            id_dst[k] = wi;
            w_dst[k] = wv;
            wsum += wv;
        }
        if (int(lane +   0u) == wi) v0 = -2.0f;
        if (int(lane +  32u) == wi) v1 = -2.0f;
        if (int(lane +  64u) == wi) v2 = -2.0f;
        if (int(lane +  96u) == wi) v3 = -2.0f;
        if (int(lane + 128u) == wi) v4 = -2.0f;
        if (int(lane + 160u) == wi) v5 = -2.0f;
        if (int(lane + 192u) == wi) v6 = -2.0f;
        if (int(lane + 224u) == wi) v7 = -2.0f;
    }
    if (write_all && lane == 0u) {
        float inv = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
        for (uint k = 0u; k < topk; ++k) w_dst[k] *= inv;
        w_dst[topk] = sigmoid_f(rl[n_exp]);
    }
    return res_id;
}

static inline int mcpo_router_select_slot_raw(
    device const float *rl, uint n_exp, uint want_slot, ushort lane)
{
    float v0 = (lane +   0u < n_exp) ? rl[lane +   0u] : -INFINITY;
    float v1 = (lane +  32u < n_exp) ? rl[lane +  32u] : -INFINITY;
    float v2 = (lane +  64u < n_exp) ? rl[lane +  64u] : -INFINITY;
    float v3 = (lane +  96u < n_exp) ? rl[lane +  96u] : -INFINITY;
    float v4 = (lane + 128u < n_exp) ? rl[lane + 128u] : -INFINITY;
    float v5 = (lane + 160u < n_exp) ? rl[lane + 160u] : -INFINITY;
    float v6 = (lane + 192u < n_exp) ? rl[lane + 192u] : -INFINITY;
    float v7 = (lane + 224u < n_exp) ? rl[lane + 224u] : -INFINITY;
    int res_id = 0;
    for (uint k = 0u; k <= want_slot; ++k) {
        float bv = v0; int bi = int(lane + 0u);
        if (v1 > bv) { bv = v1; bi = int(lane +  32u); }
        if (v2 > bv) { bv = v2; bi = int(lane +  64u); }
        if (v3 > bv) { bv = v3; bi = int(lane +  96u); }
        if (v4 > bv) { bv = v4; bi = int(lane + 128u); }
        if (v5 > bv) { bv = v5; bi = int(lane + 160u); }
        if (v6 > bv) { bv = v6; bi = int(lane + 192u); }
        if (v7 > bv) { bv = v7; bi = int(lane + 224u); }
        float smx = simd_max(bv);
        uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
        int wi = simd_broadcast(bi, wl);
        if (k == want_slot) res_id = wi;
        if (int(lane +   0u) == wi) v0 = -INFINITY;
        if (int(lane +  32u) == wi) v1 = -INFINITY;
        if (int(lane +  64u) == wi) v2 = -INFINITY;
        if (int(lane +  96u) == wi) v3 = -INFINITY;
        if (int(lane + 128u) == wi) v4 = -INFINITY;
        if (int(lane + 160u) == wi) v5 = -INFINITY;
        if (int(lane + 192u) == wi) v6 = -INFINITY;
        if (int(lane + 224u) == wi) v7 = -INFINITY;
    }
    return res_id;
}

kernel void mcpo_router_topk(
    constant uint *cfg [[buffer(0)]],
    device const float *r_logits [[buffer(1)]],
    device int *top_ids [[buffer(2)]],
    device float *top_w [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_exp = cfg[0];
    uint topk = cfg[1];
    device const float *rl = r_logits + ulong(tok) * (n_exp + 1u);
    mcpo_router_select_slot(rl, n_exp, topk, 0u, true,
                            top_ids + ulong(tok) * topk,
                            top_w + ulong(tok) * (topk + 1u), lane);
}

kernel void mcpo_moe_gu_q4a_m1_rt_4r_sk4(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate_exps [[buffer(1)]],
    device const uchar *w_up_exps [[buffer(2)]],
    device const uchar *w_gate_sh [[buffer(3)]],
    device const uchar *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const float *r_logits [[buffer(6)]],
    device int *top_ids [[buffer(7)]],
    device float *top_w [[buffer(8)]],
    device float *moe_act [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint n_exp = cfg[3];
    uint slot = tgpig.y;
    threadgroup int s_exp;
    if (slot < topk) {
        if (sg == 0u) {
            int eid = (tgpig.x == 0u && slot == 0u)
                ? mcpo_router_select_slot(r_logits, n_exp, topk, 0u, true, top_ids, top_w, lane)
                : mcpo_router_select_slot_raw(r_logits, n_exp, slot, lane);
            if (lane == 0u) s_exp = eid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint r0 = tgpig.x * 4u;
    if (r0 >= n_ff) return;
    uint nb16 = dim >> 4;
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;
    uint s = r0 >> 5, lr = r0 & 31u;

    int eid = (slot < topk) ? s_exp : 0;
    device const uchar *wg = (slot < topk) ? (w_gate_exps + ulong(eid) * exp_bytes) : w_gate_sh;
    device const uchar *wu = (slot < topk) ? (w_up_exps + ulong(eid) * exp_bytes) : w_up_sh;
    device const uint2 *wgq_s = (device const uint2 *)wg + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wgd_s = (device const half2 *)(wg + ulong(n_pad) * (dim >> 1)) + ulong(s) * ng * 32u + lr;
    device const uint2 *wuq_s = (device const uint2 *)wu + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wud_s = (device const half2 *)(wu + ulong(n_pad) * (dim >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)x;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    uint tid = sg * 32u + lane;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint b = tid; b < nb16; b += 128u) {
        uint xi4 = b << 2;
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        uint g = b >> 2, sub = b & 3u;
        ulong qo = ulong(g) * 128u + sub;
        ulong doff = ulong(g) * 32u;
        half4 gd01 = *(device const half4 *)(wgd_s + doff);
        half4 gd23 = *(device const half4 *)(wgd_s + doff + 2u);
        half4 ud01 = *(device const half4 *)(wud_s + doff);
        half4 ud23 = *(device const half4 *)(wud_s + doff + 2u);
        g0 += q4a_dot16_ns(wgq_s[qo], v0, v1, v2, v3, xsum, gd01.xy);
        u0 += q4a_dot16_ns(wuq_s[qo], v0, v1, v2, v3, xsum, ud01.xy);
        g1 += q4a_dot16_ns(wgq_s[qo + 4u], v0, v1, v2, v3, xsum, gd01.zw);
        u1 += q4a_dot16_ns(wuq_s[qo + 4u], v0, v1, v2, v3, xsum, ud01.zw);
        g2 += q4a_dot16_ns(wgq_s[qo + 8u], v0, v1, v2, v3, xsum, gd23.xy);
        u2 += q4a_dot16_ns(wuq_s[qo + 8u], v0, v1, v2, v3, xsum, ud23.xy);
        g3 += q4a_dot16_ns(wgq_s[qo + 12u], v0, v1, v2, v3, xsum, gd23.zw);
        u3 += q4a_dot16_ns(wuq_s[qo + 12u], v0, v1, v2, v3, xsum, ud23.zw);
    }
    threadgroup float rg[4][4], ru[4][4];
    g0 = simd_sum(g0); g1 = simd_sum(g1); g2 = simd_sum(g2); g3 = simd_sum(g3);
    u0 = simd_sum(u0); u1 = simd_sum(u1); u2 = simd_sum(u2); u3 = simd_sum(u3);
    if (lane == 0u) {
        rg[sg][0] = g0; rg[sg][1] = g1; rg[sg][2] = g2; rg[sg][3] = g3;
        ru[sg][0] = u0; ru[sg][1] = u1; ru[sg][2] = u2; ru[sg][3] = u3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u && (r0 + lane) < n_ff) {
        float gv = (rg[0][lane] + rg[1][lane]) + (rg[2][lane] + rg[3][lane]);
        float uv = (ru[0][lane] + ru[1][lane]) + (ru[2][lane] + ru[3][lane]);
        moe_act[ulong(slot) * n_ff + r0 + lane] = silu_f(gv) * uv;
    }
}

kernel void mcpo_moe_gu_q4a_m1_rt(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate_exps [[buffer(1)]],
    device const uchar *w_up_exps [[buffer(2)]],
    device const uchar *w_gate_sh [[buffer(3)]],
    device const uchar *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const float *r_logits [[buffer(6)]],
    device int *top_ids [[buffer(7)]],
    device float *top_w [[buffer(8)]],
    device float *moe_act [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint n_exp = cfg[3];
    uint slot = tgpig.y;
    threadgroup int s_exp;
    if (slot < topk) {
        if (sg == 0u) {
            int eid = (tgpig.x == 0u && slot == 0u)
                ? mcpo_router_select_slot(r_logits, n_exp, topk, 0u, true, top_ids, top_w, lane)
                : mcpo_router_select_slot_raw(r_logits, n_exp, slot, lane);
            if (lane == 0u) s_exp = eid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint r0 = (tgpig.x * 2u + sg) * 4u;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff, ok2 = (r0 + 2u) < n_ff, ok3 = (r0 + 3u) < n_ff;
    uint nb16 = dim >> 4;
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;
    uint s = r0 >> 5, lr = r0 & 31u;

    int eid = (slot < topk) ? s_exp : 0;
    device const uchar *wg = (slot < topk) ? (w_gate_exps + ulong(eid) * exp_bytes) : w_gate_sh;
    device const uchar *wu = (slot < topk) ? (w_up_exps + ulong(eid) * exp_bytes) : w_up_sh;
    device const uint2 *wgq_s = (device const uint2 *)wg + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wgd_s = (device const half2 *)(wg + ulong(n_pad) * (dim >> 1)) + ulong(s) * ng * 32u + lr;
    device const uint2 *wuq_s = (device const uint2 *)wu + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wud_s = (device const half2 *)(wu + ulong(n_pad) * (dim >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)x;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint b = lane; b < nb16; b += 32u) {
        uint xi4 = b << 2;
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        uint g = b >> 2, sub = b & 3u;
        ulong qo = ulong(g) * 128u + sub;
        ulong doff = ulong(g) * 32u;
        half4 gd01 = *(device const half4 *)(wgd_s + doff);
        half4 gd23 = *(device const half4 *)(wgd_s + doff + 2u);
        half4 ud01 = *(device const half4 *)(wud_s + doff);
        half4 ud23 = *(device const half4 *)(wud_s + doff + 2u);
        g0 += q4a_dot16_ns(wgq_s[qo], v0, v1, v2, v3, xsum, gd01.xy);
        u0 += q4a_dot16_ns(wuq_s[qo], v0, v1, v2, v3, xsum, ud01.xy);
        g1 += q4a_dot16_ns(wgq_s[qo + 4u], v0, v1, v2, v3, xsum, gd01.zw);
        u1 += q4a_dot16_ns(wuq_s[qo + 4u], v0, v1, v2, v3, xsum, ud01.zw);
        g2 += q4a_dot16_ns(wgq_s[qo + 8u], v0, v1, v2, v3, xsum, gd23.xy);
        u2 += q4a_dot16_ns(wuq_s[qo + 8u], v0, v1, v2, v3, xsum, ud23.xy);
        g3 += q4a_dot16_ns(wgq_s[qo + 12u], v0, v1, v2, v3, xsum, gd23.zw);
        u3 += q4a_dot16_ns(wuq_s[qo + 12u], v0, v1, v2, v3, xsum, ud23.zw);
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1); g2 = simd_sum(g2); g3 = simd_sum(g3);
    u0 = simd_sum(u0); u1 = simd_sum(u1); u2 = simd_sum(u2); u3 = simd_sum(u3);
    if (lane == 0u) {
        ulong out_off = ulong(slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
        if (ok2) moe_act[out_off + 2u] = silu_f(g2) * u2;
        if (ok3) moe_act[out_off + 3u] = silu_f(g3) * u3;
    }
}

kernel void mcpo_moe_gu_q4_k_m1_rt(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_gate_exps [[buffer(1)]],
    device const block_q4_K *w_up_exps [[buffer(2)]],
    device const block_q4_K *w_gate_sh [[buffer(3)]],
    device const block_q4_K *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const float *r_logits [[buffer(6)]],
    device int *top_ids [[buffer(7)]],
    device float *top_w [[buffer(8)]],
    device float *moe_act [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint n_exp = cfg[3];
    uint slot = tgpig.y;
    threadgroup int s_exp;
    if (slot < topk) {
        if (sg == 0u) {
            int eid = (tgpig.x == 0u && slot == 0u)
                ? mcpo_router_select_slot(r_logits, n_exp, topk, 0u, true, top_ids, top_w, lane)
                : mcpo_router_select_slot_raw(r_logits, n_exp, slot, lane);
            if (lane == 0u) s_exp = eid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint nb = dim >> 8;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;
    int eid = (slot < topk) ? s_exp : 0;

    device const block_q4_K *wg_base = (slot < topk) ? (w_gate_exps + ulong(eid) * n_ff * nb) : w_gate_sh;
    device const block_q4_K *wu_base = (slot < topk) ? (w_up_exps + ulong(eid) * n_ff * nb) : w_up_sh;
    device const block_q4_K *wg0 = wg_base + ulong(r0) * nb;
    device const block_q4_K *wg1 = ok1 ? (wg0 + nb) : wg0;
    device const block_q4_K *wu0 = wu_base + ulong(r0) * nb;
    device const block_q4_K *wu1 = ok1 ? (wu0 + nb) : wu0;

    uint ib = lane >> 3;
    uint j = (lane >> 1) & 3u;
    uint l = (lane & 1u) * 16u;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint b = ib; b < nb; b += 4u) {
        device const float *xt = x + b * 256u + j * 64u + l;
        uint4 qg0 = *(device const uint4 *)(wg0[b].qs + j * 32u + l);
        uint4 qu0 = *(device const uint4 *)(wu0[b].qs + j * 32u + l);
        uint4 qg1 = *(device const uint4 *)(wg1[b].qs + j * 32u + l);
        uint4 qu1 = *(device const uint4 *)(wu1[b].qs + j * 32u + l);
        float s0 = 0.0f, s1 = 0.0f;
        float dg0_0 = 0.0f, dg1_0 = 0.0f, du0_0 = 0.0f, du1_0 = 0.0f;
        float dg0_1 = 0.0f, dg1_1 = 0.0f, du0_1 = 0.0f, du1_1 = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float4 x0 = *(device const float4 *)(xt + c * 4u);
            float4 x1 = *(device const float4 *)(xt + 32u + c * 4u);
            s0 += (x0.x + x0.y) + (x0.z + x0.w);
            s1 += (x1.x + x1.y) + (x1.z + x1.w);
            uchar4 a0 = as_type<uchar4>(qg0[c]);
            dg0_0 += dot(float4(a0 & 0x0Fu), x0);
            dg1_0 += dot(float4(a0 >> 4), x1);
            uchar4 b0 = as_type<uchar4>(qu0[c]);
            du0_0 += dot(float4(b0 & 0x0Fu), x0);
            du1_0 += dot(float4(b0 >> 4), x1);
            if (ok1) {
                uchar4 a1 = as_type<uchar4>(qg1[c]);
                dg0_1 += dot(float4(a1 & 0x0Fu), x0);
                dg1_1 += dot(float4(a1 >> 4), x1);
                uchar4 b1 = as_type<uchar4>(qu1[c]);
                du0_1 += dot(float4(b1 & 0x0Fu), x0);
                du1_1 += dot(float4(b1 >> 4), x1);
            }
        }
        float d1, m1, d2, m2;
        q4_k_scales(wg0[b], j, d1, m1, d2, m2);
        g0 += fma(d1, dg0_0, fma(-m1, s0, fma(d2, dg1_0, -m2 * s1)));
        q4_k_scales(wu0[b], j, d1, m1, d2, m2);
        u0 += fma(d1, du0_0, fma(-m1, s0, fma(d2, du1_0, -m2 * s1)));
        if (ok1) {
            q4_k_scales(wg1[b], j, d1, m1, d2, m2);
            g1 += fma(d1, dg0_1, fma(-m1, s0, fma(d2, dg1_1, -m2 * s1)));
            q4_k_scales(wu1[b], j, d1, m1, d2, m2);
            u1 += fma(d1, du0_1, fma(-m1, s0, fma(d2, du1_1, -m2 * s1)));
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = ulong(slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
    }
}

kernel void mcpo_moe_gu_q8_0_m1_rt(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_gate_exps [[buffer(1)]],
    device const block_q8_0 *w_up_exps [[buffer(2)]],
    device const block_q8_0 *w_gate_sh [[buffer(3)]],
    device const block_q8_0 *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const float *r_logits [[buffer(6)]],
    device int *top_ids [[buffer(7)]],
    device float *top_w [[buffer(8)]],
    device float *moe_act [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint n_exp = cfg[3];
    uint slot = tgpig.y;
    threadgroup int s_exp;
    if (slot < topk) {
        if (sg == 0u) {
            int eid = (tgpig.x == 0u && slot == 0u)
                ? mcpo_router_select_slot(r_logits, n_exp, topk, 0u, true, top_ids, top_w, lane)
                : mcpo_router_select_slot_raw(r_logits, n_exp, slot, lane);
            if (lane == 0u) s_exp = eid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint nb = dim >> 5;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;
    int eid = (slot < topk) ? s_exp : 0;

    device const block_q8_0 *wg_base = (slot < topk) ? (w_gate_exps + ulong(eid) * n_ff * nb) : w_gate_sh;
    device const block_q8_0 *wu_base = (slot < topk) ? (w_up_exps + ulong(eid) * n_ff * nb) : w_up_sh;
    device const block_q8_0 *wg0 = wg_base + ulong(r0) * nb;
    device const block_q8_0 *wg1 = ok1 ? (wg0 + nb) : wg0;
    device const block_q8_0 *wu0 = wu_base + ulong(r0) * nb;
    device const block_q8_0 *wu1 = ok1 ? (wu0 + nb) : wu0;
    device const float4 *x4 = (device const float4 *)x;

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint b = ib; b < nb; b += 8u) {
        uint xi = b * 8u + iq * 2u;
        float4 x0 = x4[xi], x1 = x4[xi + 1u];
        g0 += q8_quarter_dot(wg0[b], iq, x0, x1);
        u0 += q8_quarter_dot(wu0[b], iq, x0, x1);
        if (ok1) {
            g1 += q8_quarter_dot(wg1[b], iq, x0, x1);
            u1 += q8_quarter_dot(wu1[b], iq, x0, x1);
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = ulong(slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
    }
}

kernel void mcpo_moe_gu_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_gate_exps [[buffer(1)]],
    device const uchar *w_up_exps [[buffer(2)]],
    device const uchar *w_gate_sh [[buffer(3)]],
    device const uchar *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint nb16 = dim >> 4;
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;
    uint r0 = (tgpig.x * 2u + sg) * 4u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff, ok2 = (r0 + 2u) < n_ff, ok3 = (r0 + 3u) < n_ff;
    uint s = r0 >> 5, lr = r0 & 31u;

    device const uchar *wg = (slot < topk) ? (w_gate_exps + ulong(top_ids[ulong(tok) * topk + slot]) * exp_bytes) : w_gate_sh;
    device const uchar *wu = (slot < topk) ? (w_up_exps + ulong(top_ids[ulong(tok) * topk + slot]) * exp_bytes) : w_up_sh;
    device const uint2 *wgq_s = (device const uint2 *)wg + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wgd_s = (device const half2 *)(wg + ulong(n_pad) * (dim >> 1)) + ulong(s) * ng * 32u + lr;
    device const uint2 *wuq_s = (device const uint2 *)wu + ulong(s) * ng * 128u + lr * 4u;
    device const half2 *wud_s = (device const half2 *)(wu + ulong(n_pad) * (dim >> 1)) + ulong(s) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)(x + ulong(tok) * dim);
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint b = lane; b < nb16; b += 32u) {
        uint xi4 = b << 2;
        float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
        float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                   + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        uint g = b >> 2, sub = b & 3u;
        ulong qo = ulong(g) * 128u + sub;
        ulong doff = ulong(g) * 32u;
        half4 gd01 = *(device const half4 *)(wgd_s + doff);
        half4 gd23 = *(device const half4 *)(wgd_s + doff + 2u);
        half4 ud01 = *(device const half4 *)(wud_s + doff);
        half4 ud23 = *(device const half4 *)(wud_s + doff + 2u);
        g0 += q4a_dot16_ns(wgq_s[qo], v0, v1, v2, v3, xsum, gd01.xy);
        u0 += q4a_dot16_ns(wuq_s[qo], v0, v1, v2, v3, xsum, ud01.xy);
        g1 += q4a_dot16_ns(wgq_s[qo + 4u], v0, v1, v2, v3, xsum, gd01.zw);
        u1 += q4a_dot16_ns(wuq_s[qo + 4u], v0, v1, v2, v3, xsum, ud01.zw);
        g2 += q4a_dot16_ns(wgq_s[qo + 8u], v0, v1, v2, v3, xsum, gd23.xy);
        u2 += q4a_dot16_ns(wuq_s[qo + 8u], v0, v1, v2, v3, xsum, ud23.xy);
        g3 += q4a_dot16_ns(wgq_s[qo + 12u], v0, v1, v2, v3, xsum, gd23.zw);
        u3 += q4a_dot16_ns(wuq_s[qo + 12u], v0, v1, v2, v3, xsum, ud23.zw);
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1); g2 = simd_sum(g2); g3 = simd_sum(g3);
    u0 = simd_sum(u0); u1 = simd_sum(u1); u2 = simd_sum(u2); u3 = simd_sum(u3);
    if (lane == 0u) {
        ulong out_off = (ulong(tok) * (topk + 1u) + slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
        if (ok2) moe_act[out_off + 2u] = silu_f(g2) * u2;
        if (ok3) moe_act[out_off + 3u] = silu_f(g3) * u3;
    }
}

kernel void mcpo_moe_gu_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_gate_exps [[buffer(1)]],
    device const block_q4_K *w_up_exps [[buffer(2)]],
    device const block_q4_K *w_gate_sh [[buffer(3)]],
    device const block_q4_K *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint nb = dim >> 8;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;

    device const block_q4_K *wg_base = (slot < topk) ? (w_gate_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * nb) : w_gate_sh;
    device const block_q4_K *wu_base = (slot < topk) ? (w_up_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * nb) : w_up_sh;
    device const block_q4_K *wg0 = wg_base + ulong(r0) * nb;
    device const block_q4_K *wg1 = ok1 ? (wg0 + nb) : wg0;
    device const block_q4_K *wu0 = wu_base + ulong(r0) * nb;
    device const block_q4_K *wu1 = ok1 ? (wu0 + nb) : wu0;
    device const float *xt = x + ulong(tok) * dim;

    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint xb = b * 256u + j * 64u + l;
        float4 x0 = *(device const float4 *)(xt + xb);
        float4 x1 = *(device const float4 *)(xt + xb + 32u);
        float s0 = (x0.x + x0.y) + (x0.z + x0.w);
        float s1 = (x1.x + x1.y) + (x1.z + x1.w);
        g0 += q4_k_lane_dot(wg0[b], j, l, x0, x1, s0, s1);
        u0 += q4_k_lane_dot(wu0[b], j, l, x0, x1, s0, s1);
        if (ok1) {
            g1 += q4_k_lane_dot(wg1[b], j, l, x0, x1, s0, s1);
            u1 += q4_k_lane_dot(wu1[b], j, l, x0, x1, s0, s1);
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = (ulong(tok) * (topk + 1u) + slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
    }
}

kernel void mcpo_moe_gu_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_gate_exps [[buffer(1)]],
    device const block_q8_0 *w_up_exps [[buffer(2)]],
    device const block_q8_0 *w_gate_sh [[buffer(3)]],
    device const block_q8_0 *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint nb = dim >> 5;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;

    device const block_q8_0 *wg_base = (slot < topk) ? (w_gate_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * nb) : w_gate_sh;
    device const block_q8_0 *wu_base = (slot < topk) ? (w_up_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * nb) : w_up_sh;
    device const block_q8_0 *wg0 = wg_base + ulong(r0) * nb;
    device const block_q8_0 *wg1 = ok1 ? (wg0 + nb) : wg0;
    device const block_q8_0 *wu0 = wu_base + ulong(r0) * nb;
    device const block_q8_0 *wu1 = ok1 ? (wu0 + nb) : wu0;
    device const float4 *x4 = (device const float4 *)(x + ulong(tok) * dim);

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint b = ib; b < nb; b += 8u) {
        uint xi = b * 8u + iq * 2u;
        float4 x0 = x4[xi], x1 = x4[xi + 1u];
        g0 += q8_quarter_dot(wg0[b], iq, x0, x1);
        u0 += q8_quarter_dot(wu0[b], iq, x0, x1);
        if (ok1) {
            g1 += q8_quarter_dot(wg1[b], iq, x0, x1);
            u1 += q8_quarter_dot(wu1[b], iq, x0, x1);
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = (ulong(tok) * (topk + 1u) + slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
    }
}

kernel void mcpo_moe_gu_f16(
    constant uint *cfg [[buffer(0)]],
    device const half *w_gate_exps [[buffer(1)]],
    device const half *w_up_exps [[buffer(2)]],
    device const half *w_gate_sh [[buffer(3)]],
    device const half *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint d4 = dim >> 2;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;

    device const half4 *wg_base = (slot < topk) ? ((device const half4 *)w_gate_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * d4) : (device const half4 *)w_gate_sh;
    device const half4 *wu_base = (slot < topk) ? ((device const half4 *)w_up_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * d4) : (device const half4 *)w_up_sh;
    device const half4 *wg0 = wg_base + ulong(r0) * d4;
    device const half4 *wg1 = ok1 ? (wg0 + d4) : wg0;
    device const half4 *wu0 = wu_base + ulong(r0) * d4;
    device const half4 *wu1 = ok1 ? (wu0 + d4) : wu0;
    device const float4 *x4 = (device const float4 *)(x + ulong(tok) * dim);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 xv = x4[i];
        g0 += dot(float4(wg0[i]), xv);
        u0 += dot(float4(wu0[i]), xv);
        if (ok1) {
            g1 += dot(float4(wg1[i]), xv);
            u1 += dot(float4(wu1[i]), xv);
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = (ulong(tok) * (topk + 1u) + slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
    }
}

kernel void mcpo_moe_gu_bf16(
    constant uint *cfg [[buffer(0)]],
    device const bfloat *w_gate_exps [[buffer(1)]],
    device const bfloat *w_up_exps [[buffer(2)]],
    device const bfloat *w_gate_sh [[buffer(3)]],
    device const bfloat *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint d4 = dim >> 2;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;
    device const bfloat4 *wg_base = (slot < topk) ? ((device const bfloat4 *)w_gate_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * d4) : (device const bfloat4 *)w_gate_sh;
    device const bfloat4 *wu_base = (slot < topk) ? ((device const bfloat4 *)w_up_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * d4) : (device const bfloat4 *)w_up_sh;
    device const bfloat4 *wg0 = wg_base + ulong(r0) * d4;
    device const bfloat4 *wg1 = ok1 ? (wg0 + d4) : wg0;
    device const bfloat4 *wu0 = wu_base + ulong(r0) * d4;
    device const bfloat4 *wu1 = ok1 ? (wu0 + d4) : wu0;
    device const float4 *x4 = (device const float4 *)(x + ulong(tok) * dim);
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 xv = x4[i];
        g0 += dot(float4(wg0[i]), xv);
        u0 += dot(float4(wu0[i]), xv);
        if (ok1) { g1 += dot(float4(wg1[i]), xv); u1 += dot(float4(wu1[i]), xv); }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = (ulong(tok) * (topk + 1u) + slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
    }
}

kernel void mcpo_moe_gu_f32(
    constant uint *cfg [[buffer(0)]],
    device const float *w_gate_exps [[buffer(1)]],
    device const float *w_up_exps [[buffer(2)]],
    device const float *w_gate_sh [[buffer(3)]],
    device const float *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint d4 = dim >> 2;
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    uint slot = tgpig.y;
    uint tok = tgpig.z;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;
    device const float4 *wg_base = (slot < topk) ? ((device const float4 *)w_gate_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * d4) : (device const float4 *)w_gate_sh;
    device const float4 *wu_base = (slot < topk) ? ((device const float4 *)w_up_exps + ulong(top_ids[ulong(tok) * topk + slot]) * n_ff * d4) : (device const float4 *)w_up_sh;
    device const float4 *wg0 = wg_base + ulong(r0) * d4;
    device const float4 *wg1 = ok1 ? (wg0 + d4) : wg0;
    device const float4 *wu0 = wu_base + ulong(r0) * d4;
    device const float4 *wu1 = ok1 ? (wu0 + d4) : wu0;
    device const float4 *x4 = (device const float4 *)(x + ulong(tok) * dim);
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 xv = x4[i];
        g0 += dot(wg0[i], xv);
        u0 += dot(wu0[i], xv);
        if (ok1) { g1 += dot(wg1[i], xv); u1 += dot(wu1[i], xv); }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = (ulong(tok) * (topk + 1u) + slot) * n_ff + r0;
        moe_act[out_off] = silu_f(g0) * u0;
        if (ok1) moe_act[out_off + 1u] = silu_f(g1) * u1;
    }
}

kernel void mcpo_moe_dn_add_q4a_e3(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn_exps [[buffer(1)]],
    device const uchar *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint n_slots = topk + 1u;
    uint nb16 = n_ff >> 4;
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * ng * 4u;
    uint r0 = tgpig.x * 4u;
    uint tok = tgpig.y;
    if (r0 >= dim) return;
    uint st = r0 >> 5, lr = r0 & 31u;

    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * n_slots;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    if (n_ff == 512u) {
        uint g = lane >> 2, sub = lane & 3u;
        uint xi4 = lane << 2;
        ulong qoff = ulong(st) * 8u * 128u + ulong(g) * 128u + lr * 4u + sub;
        ulong doff = ulong(st) * 8u * 32u + ulong(g) * 32u + lr;
        for (uint s = sg; s < n_slots; s += 3u) {
            float wgt = ws[s];
            device const uchar *wb = (s < topk) ? (w_dn_exps + ulong(ids[s]) * exp_bytes) : w_dn_sh;
            device const uint2 *wq = (device const uint2 *)wb + qoff;
            device const half2 *wd = (device const half2 *)(wb + ulong(n_pad) * 256u) + doff;
            uint2 q0 = wq[0], q1 = wq[4], q2 = wq[8], q3 = wq[12];
            half4 d01 = *(device const half4 *)(wd);
            half4 d23 = *(device const half4 *)(wd + 2u);
            device const float4 *xa = (device const float4 *)(moe_act + (ulong(tok) * n_slots + s) * 512u) + xi4;
            float4 v0 = xa[0], v1 = xa[1], v2 = xa[2], v3 = xa[3];
            float xs = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                     + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
            v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
            tot0 = fma(q4a_dot16_ns(q0, v0, v1, v2, v3, xs, d01.xy), wgt, tot0);
            tot1 = fma(q4a_dot16_ns(q1, v0, v1, v2, v3, xs, d01.zw), wgt, tot1);
            tot2 = fma(q4a_dot16_ns(q2, v0, v1, v2, v3, xs, d23.xy), wgt, tot2);
            tot3 = fma(q4a_dot16_ns(q3, v0, v1, v2, v3, xs, d23.zw), wgt, tot3);
        }
    } else {
        for (uint s = sg; s < n_slots; s += 3u) {
            float wgt = ws[s];
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * n_slots + s) * n_ff);
            device const uchar *wb = (s < topk) ? (w_dn_exps + ulong(ids[s]) * exp_bytes) : w_dn_sh;
            device const uint2 *wq_s = (device const uint2 *)wb + ulong(st) * ng * 128u + lr * 4u;
            device const half2 *wd_s = (device const half2 *)(wb + ulong(n_pad) * (n_ff >> 1)) + ulong(st) * ng * 32u + lr;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint b = lane; b < nb16; b += 32u) {
                uint xi4 = b << 2;
                float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
                float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                           + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
                v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
                uint g = b >> 2, sub = b & 3u;
                device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
                device const half2 *dg = wd_s + ulong(g) * 32u;
                half4 d01 = *(device const half4 *)(dg);
                half4 d23 = *(device const half4 *)(dg + 2u);
                a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, d01.xy);
                a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, d01.zw);
                a2 += q4a_dot16_ns(qg[8], v0, v1, v2, v3, xsum, d23.xy);
                a3 += q4a_dot16_ns(qg[12], v0, v1, v2, v3, xsum, d23.zw);
            }
            tot0 = fma(a0, wgt, tot0);
            tot1 = fma(a1, wgt, tot1);
            tot2 = fma(a2, wgt, tot2);
            tot3 = fma(a3, wgt, tot3);
        }
    }
    threadgroup float red[3][4];
    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1); tot2 = simd_sum(tot2); tot3 = simd_sum(tot3);
    if (lane == 0u) {
        red[sg][0] = tot0; red[sg][1] = tot1; red[sg][2] = tot2; red[sg][3] = tot3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u && (r0 + lane) < dim) {
        res[ulong(tok) * dim + r0 + lane] += (red[0][lane] + red[1][lane]) + red[2][lane];
    }
}

kernel void mcpo_moe_dn_add_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn_exps [[buffer(1)]],
    device const uchar *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint n_slots = topk + 1u;
    uint nb16 = n_ff >> 4;
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * ng * 4u;
    uint r0 = (tgpig.x * 2u + sg) * 2u;
    uint tok = tgpig.y;
    if (r0 >= dim) return;
    bool ok1 = (r0 + 1u) < dim;
    uint st = r0 >> 5, lr = r0 & 31u;

    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * n_slots;
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    float tot0 = 0.0f, tot1 = 0.0f;

    if (n_ff == 512u) {
        uint g = lane >> 2, sub = lane & 3u;
        uint xi4 = lane << 2;
        ulong qoff = ulong(st) * 8u * 128u + ulong(g) * 128u + lr * 4u + sub;
        ulong doff = ulong(st) * 8u * 32u + ulong(g) * 32u + lr;
        uint s = 0u;
        for (; s + 1u < n_slots; s += 2u) {
            uint sl0 = (s + tgpig.x) % n_slots;
            uint sl1 = (s + 1u + tgpig.x) % n_slots;
            float wgt0 = ws[sl0], wgt1 = ws[sl1];
            device const uchar *wb0 = (sl0 < topk) ? (w_dn_exps + ulong(ids[sl0]) * exp_bytes) : w_dn_sh;
            device const uchar *wb1 = (sl1 < topk) ? (w_dn_exps + ulong(ids[sl1]) * exp_bytes) : w_dn_sh;
            device const uint2 *wq0 = (device const uint2 *)wb0 + qoff;
            half4 da = *(device const half4 *)((device const half2 *)(wb0 + ulong(n_pad) * 256u) + doff);
            device const uint2 *wq1 = (device const uint2 *)wb1 + qoff;
            half4 db = *(device const half4 *)((device const half2 *)(wb1 + ulong(n_pad) * 256u) + doff);
            uint2 qa0 = wq0[0], qa1 = wq0[4];
            uint2 qb0 = wq1[0], qb1 = wq1[4];

            device const float4 *xa = (device const float4 *)(moe_act + (ulong(tok) * n_slots + sl0) * 512u) + xi4;
            float4 v0 = xa[0], v1 = xa[1], v2 = xa[2], v3 = xa[3];
            float xs = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                     + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
            v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
            tot0 = fma(q4a_dot16_ns(qa0, v0, v1, v2, v3, xs, da.xy), wgt0, tot0);
            tot1 = fma(q4a_dot16_ns(qa1, v0, v1, v2, v3, xs, da.zw), wgt0, tot1);

            device const float4 *xb = (device const float4 *)(moe_act + (ulong(tok) * n_slots + sl1) * 512u) + xi4;
            v0 = xb[0]; v1 = xb[1]; v2 = xb[2]; v3 = xb[3];
            xs = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
               + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
            v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
            tot0 = fma(q4a_dot16_ns(qb0, v0, v1, v2, v3, xs, db.xy), wgt1, tot0);
            tot1 = fma(q4a_dot16_ns(qb1, v0, v1, v2, v3, xs, db.zw), wgt1, tot1);
        }
        if (s < n_slots) {
            uint sl = (s + tgpig.x) % n_slots;
            float wgt = ws[sl];
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * n_slots + sl) * 512u) + xi4;
            float4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
            float xs = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                     + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
            v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
            device const uchar *wb = (sl < topk) ? (w_dn_exps + ulong(ids[sl]) * exp_bytes) : w_dn_sh;
            device const uint2 *wq2 = (device const uint2 *)wb + qoff;
            half4 da = *(device const half4 *)((device const half2 *)(wb + ulong(n_pad) * 256u) + doff);
            tot0 = fma(q4a_dot16_ns(wq2[0], v0, v1, v2, v3, xs, da.xy), wgt, tot0);
            tot1 = fma(q4a_dot16_ns(wq2[4], v0, v1, v2, v3, xs, da.zw), wgt, tot1);
        }
    } else {
        for (uint s = 0u; s < n_slots; ++s) {
            uint slot = (s + tgpig.x) % n_slots;
            float wgt = ws[slot];
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * n_slots + slot) * n_ff);
            device const uchar *wb = (slot < topk) ? (w_dn_exps + ulong(ids[slot]) * exp_bytes) : w_dn_sh;
            device const uint2 *wq_s = (device const uint2 *)wb + ulong(st) * ng * 128u + lr * 4u;
            device const half2 *wd_s = (device const half2 *)(wb + ulong(n_pad) * (n_ff >> 1)) + ulong(st) * ng * 32u + lr;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint b = lane; b < nb16; b += 32u) {
                uint xi4 = b << 2;
                float4 v0 = x4[xi4], v1 = x4[xi4 + 1u], v2 = x4[xi4 + 2u], v3 = x4[xi4 + 3u];
                float xsum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w))
                           + ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
                v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
                uint g = b >> 2, sub = b & 3u;
                device const uint2 *qg = wq_s + ulong(g) * 128u + sub;
                half4 da = *(device const half4 *)(wd_s + ulong(g) * 32u);
                a0 += q4a_dot16_ns(qg[0], v0, v1, v2, v3, xsum, da.xy);
                a1 += q4a_dot16_ns(qg[4], v0, v1, v2, v3, xsum, da.zw);
            }
            tot0 += a0 * wgt;
            tot1 += a1 * wgt;
        }
    }
    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    if (lane == 0u) {
        device float *dst = res + ulong(tok) * dim + r0;
        dst[0] += tot0;
        if (ok1) dst[1] += tot1;
    }
}

kernel void mcpo_moe_dn_add_q6_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *w_dn_exps [[buffer(1)]],
    device const block_q6_K *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint n_slots = topk + 1u;
    uint nb = n_ff >> 8;
    uint r0 = (tgpig.x * 2u + sg) * 2u;
    uint tok = tgpig.y;
    if (r0 >= dim) return;
    bool ok1 = (r0 + 1u) < dim;

    uint ib = lane >> 4;
    uint half_idx = (lane >> 3) & 1u;
    uint l = (lane & 7u) * 4u;
    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * n_slots;
    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint s = 0u; s < n_slots; ++s) {
        uint slot = (s + tgpig.x) % n_slots;
        float wgt = ws[slot];
        device const float *xt = moe_act + (ulong(tok) * n_slots + slot) * n_ff;
        device const block_q6_K *wb = (slot < topk) ? (w_dn_exps + ulong(ids[slot]) * dim * nb) : w_dn_sh;
        device const block_q6_K *w0 = wb + ulong(r0) * nb;
        device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint b = ib; b < nb; b += 2u) {
            device const float *xp = xt + b * 256u + half_idx * 128u + l;
            float4 x0 = *(device const float4 *)(xp);
            float4 x1 = *(device const float4 *)(xp + 32u);
            float4 x2 = *(device const float4 *)(xp + 64u);
            float4 x3 = *(device const float4 *)(xp + 96u);
            float m0 = -32.0f * ((x0.x + x0.y) + (x0.z + x0.w));
            float m1 = -32.0f * ((x1.x + x1.y) + (x1.z + x1.w));
            float m2 = -32.0f * ((x2.x + x2.y) + (x2.z + x2.w));
            float m3 = -32.0f * ((x3.x + x3.y) + (x3.z + x3.w));
            a0 += q6_k_lane16_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            if (ok1) a1 += q6_k_lane16_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
        }
        tot0 = fma(a0, wgt, tot0);
        tot1 = fma(a1, wgt, tot1);
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0u) {
        res[ulong(tok) * dim + r0] += tot0;
        if (ok1) res[ulong(tok) * dim + r0 + 1u] += tot1;
    }
}

kernel void mcpo_moe_dn_add_q6_k_e3(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *w_dn_exps [[buffer(1)]],
    device const block_q6_K *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint n_slots = topk + 1u;
    uint nb = n_ff >> 8;
    uint r0 = tgpig.x * 2u;
    uint tok = tgpig.y;
    if (r0 >= dim) return;

    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * n_slots;
    threadgroup float red[3][2];

    if (n_ff == 512u) {
        uint lr = lane >> 4;
        uint row = ((r0 + lr) < dim) ? (r0 + lr) : r0;
        uint b = (lane >> 3) & 1u;
        uint half_idx = (lane >> 2) & 1u;
        uint l0 = (lane & 3u) * 8u;
        float tot = 0.0f;
        for (uint s = sg; s < n_slots; s += 3u) {
            float wgt = ws[s];
            device const float *xp = moe_act + (ulong(tok) * n_slots + s) * 512u + b * 256u + half_idx * 128u + l0;
            device const block_q6_K *wb = (s < topk) ? (w_dn_exps + ulong(ids[s]) * dim * 2u) : w_dn_sh;
            device const block_q6_K &blk = wb[ulong(row) * 2u + b];
            device const ushort *p_ql0 = (device const ushort *)(blk.ql + half_idx * 64u + l0);
            device const ushort *p_ql1 = p_ql0 + 16u;
            device const ushort *p_qh  = (device const ushort *)(blk.qh + half_idx * 32u + l0);
            device const char *sc = blk.scales + half_idx * 8u + (l0 >> 4);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 2u; ++k) {
                float4 x0 = *(device const float4 *)(xp + k * 4u);
                float4 x1 = *(device const float4 *)(xp + 32u + k * 4u);
                float4 x2 = *(device const float4 *)(xp + 64u + k * 4u);
                float4 x3 = *(device const float4 *)(xp + 96u + k * 4u);
                m0 += (x0.x + x0.y) + (x0.z + x0.w);
                m1 += (x1.x + x1.y) + (x1.z + x1.w);
                m2 += (x2.x + x2.y) + (x2.z + x2.w);
                m3 += (x3.x + x3.y) + (x3.z + x3.w);
                ushort a0 = p_ql0[k * 2u], a1 = p_ql0[k * 2u + 1u];
                ushort b0 = p_ql1[k * 2u], b1 = p_ql1[k * 2u + 1u];
                ushort h0 = p_qh[k * 2u],  h1 = p_qh[k * 2u + 1u];
                float4 q0 = float4(
                    float((a0 & 0x0Fu) | ((h0 & 0x03u) << 4)),
                    float(((a0 >> 8) & 0x0Fu) | (((h0 >> 8) & 0x03u) << 4)),
                    float((a1 & 0x0Fu) | ((h1 & 0x03u) << 4)),
                    float(((a1 >> 8) & 0x0Fu) | (((h1 >> 8) & 0x03u) << 4)));
                float4 q1 = float4(
                    float((b0 & 0x0Fu) | (((h0 >> 2) & 0x03u) << 4)),
                    float(((b0 >> 8) & 0x0Fu) | (((h0 >> 10) & 0x03u) << 4)),
                    float((b1 & 0x0Fu) | (((h1 >> 2) & 0x03u) << 4)),
                    float(((b1 >> 8) & 0x0Fu) | (((h1 >> 10) & 0x03u) << 4)));
                float4 q2 = float4(
                    float(((a0 >> 4) & 0x0Fu) | (((h0 >> 4) & 0x03u) << 4)),
                    float(((a0 >> 12) & 0x0Fu) | (((h0 >> 12) & 0x03u) << 4)),
                    float(((a1 >> 4) & 0x0Fu) | (((h1 >> 4) & 0x03u) << 4)),
                    float(((a1 >> 12) & 0x0Fu) | (((h1 >> 12) & 0x03u) << 4)));
                float4 q3 = float4(
                    float(((b0 >> 4) & 0x0Fu) | (((h0 >> 6) & 0x03u) << 4)),
                    float(((b0 >> 12) & 0x0Fu) | (((h0 >> 14) & 0x03u) << 4)),
                    float(((b1 >> 4) & 0x0Fu) | (((h1 >> 6) & 0x03u) << 4)),
                    float(((b1 >> 12) & 0x0Fu) | (((h1 >> 14) & 0x03u) << 4)));
                d0 += dot(q0, x0);
                d1 += dot(q1, x1);
                d2 += dot(q2, x2);
                d3 += dot(q3, x3);
            }
            d0 = fma(-32.0f, m0, d0);
            d1 = fma(-32.0f, m1, d1);
            d2 = fma(-32.0f, m2, d2);
            d3 = fma(-32.0f, m3, d3);
            float a = float(blk.d) * fma(float(sc[0]), d0, fma(float(sc[2]), d1, fma(float(sc[4]), d2, float(sc[6]) * d3)));
            tot = fma(a, wgt, tot);
        }
        tot += simd_shuffle_xor(tot, 1u);
        tot += simd_shuffle_xor(tot, 2u);
        tot += simd_shuffle_xor(tot, 4u);
        tot += simd_shuffle_xor(tot, 8u);
        if ((lane & 15u) == 0u) red[sg][lr] = tot;
    } else {
        bool ok1 = (r0 + 1u) < dim;
        uint ib = lane >> 4;
        uint half_idx = (lane >> 3) & 1u;
        uint l = (lane & 7u) * 4u;
        float tot0 = 0.0f, tot1 = 0.0f;
        for (uint s = sg; s < n_slots; s += 3u) {
            float wgt = ws[s];
            device const float *xt = moe_act + (ulong(tok) * n_slots + s) * n_ff;
            device const block_q6_K *wb = (s < topk) ? (w_dn_exps + ulong(ids[s]) * dim * nb) : w_dn_sh;
            device const block_q6_K *w0 = wb + ulong(r0) * nb;
            device const block_q6_K *w1 = ok1 ? (w0 + nb) : w0;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint b = ib; b < nb; b += 2u) {
                device const float *xp = xt + b * 256u + half_idx * 128u + l;
                float4 x0 = *(device const float4 *)(xp);
                float4 x1 = *(device const float4 *)(xp + 32u);
                float4 x2 = *(device const float4 *)(xp + 64u);
                float4 x3 = *(device const float4 *)(xp + 96u);
                float m0 = -32.0f * ((x0.x + x0.y) + (x0.z + x0.w));
                float m1 = -32.0f * ((x1.x + x1.y) + (x1.z + x1.w));
                float m2 = -32.0f * ((x2.x + x2.y) + (x2.z + x2.w));
                float m3 = -32.0f * ((x3.x + x3.y) + (x3.z + x3.w));
                a0 += q6_k_lane16_dot_s(w0[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
                if (ok1) a1 += q6_k_lane16_dot_s(w1[b], half_idx, l, x0, x1, x2, x3, m0, m1, m2, m3);
            }
            tot0 = fma(a0, wgt, tot0);
            tot1 = fma(a1, wgt, tot1);
        }
        tot0 = simd_sum(tot0);
        tot1 = simd_sum(tot1);
        if (lane == 0u) {
            red[sg][0] = tot0;
            red[sg][1] = tot1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 2u && (r0 + lane) < dim) {
        res[ulong(tok) * dim + r0 + lane] += (red[0][lane] + red[1][lane]) + red[2][lane];
    }
}

kernel void mcpo_moe_dn_add_q4_k_e3(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_dn_exps [[buffer(1)]],
    device const block_q4_K *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint n_slots = topk + 1u;
    uint nb = n_ff >> 8;
    uint r0 = tgpig.x * 2u;
    uint tok = tgpig.y;
    if (r0 >= dim) return;

    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * n_slots;
    threadgroup float red[3][2];

    if (n_ff == 512u) {
        uint lr = lane >> 4;
        uint row = ((r0 + lr) < dim) ? (r0 + lr) : r0;
        uint b = (lane >> 3) & 1u;
        uint j = (lane >> 1) & 3u;
        uint l = (lane & 1u) * 16u;
        float tot = 0.0f;
        for (uint s = sg; s < n_slots; s += 3u) {
            float wgt = ws[s];
            device const float *xp = moe_act + (ulong(tok) * n_slots + s) * 512u + b * 256u + j * 64u + l;
            device const block_q4_K *wb = (s < topk) ? (w_dn_exps + ulong(ids[s]) * dim * 2u) : w_dn_sh;
            device const block_q4_K &blk = wb[ulong(row) * 2u + b];
            uint4 q = *(device const uint4 *)(blk.qs + j * 32u + l);
            float s0 = 0.0f, s1 = 0.0f, d0 = 0.0f, d1v = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float4 x0 = *(device const float4 *)(xp + c * 4u);
                float4 x1 = *(device const float4 *)(xp + 32u + c * 4u);
                s0 += (x0.x + x0.y) + (x0.z + x0.w);
                s1 += (x1.x + x1.y) + (x1.z + x1.w);
                uchar4 qb = as_type<uchar4>(q[c]);
                d0 += dot(float4(qb & 0x0Fu), x0);
                d1v += dot(float4(qb >> 4), x1);
            }
            float d1, m1, d2, m2;
            q4_k_scales(blk, j, d1, m1, d2, m2);
            tot = fma(fma(d1, d0, fma(-m1, s0, fma(d2, d1v, -m2 * s1))), wgt, tot);
        }
        tot += simd_shuffle_xor(tot, 1u);
        tot += simd_shuffle_xor(tot, 2u);
        tot += simd_shuffle_xor(tot, 4u);
        tot += simd_shuffle_xor(tot, 8u);
        if ((lane & 15u) == 0u) red[sg][lr] = tot;
    } else {
        bool ok1 = (r0 + 1u) < dim;
        uint ib = lane >> 3;
        uint j = (lane >> 1) & 3u;
        uint l = (lane & 1u) * 16u;
        float tot0 = 0.0f, tot1 = 0.0f;
        for (uint s = sg; s < n_slots; s += 3u) {
            float wgt = ws[s];
            device const float *xt = moe_act + (ulong(tok) * n_slots + s) * n_ff;
            device const block_q4_K *wb = (s < topk) ? (w_dn_exps + ulong(ids[s]) * dim * nb) : w_dn_sh;
            device const block_q4_K *w0 = wb + ulong(r0) * nb;
            device const block_q4_K *w1 = ok1 ? (w0 + nb) : w0;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint b = ib; b < nb; b += 4u) {
                device const float *xp = xt + b * 256u + j * 64u + l;
                uint4 q0 = *(device const uint4 *)(w0[b].qs + j * 32u + l);
                uint4 q1 = *(device const uint4 *)(w1[b].qs + j * 32u + l);
                float s0 = 0.0f, s1 = 0.0f;
                float d0_0 = 0.0f, d1_0 = 0.0f, d0_1 = 0.0f, d1_1 = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    float4 x0 = *(device const float4 *)(xp + c * 4u);
                    float4 x1 = *(device const float4 *)(xp + 32u + c * 4u);
                    s0 += (x0.x + x0.y) + (x0.z + x0.w);
                    s1 += (x1.x + x1.y) + (x1.z + x1.w);
                    uchar4 b0 = as_type<uchar4>(q0[c]);
                    d0_0 += dot(float4(b0 & 0x0Fu), x0);
                    d1_0 += dot(float4(b0 >> 4), x1);
                    if (ok1) {
                        uchar4 b1 = as_type<uchar4>(q1[c]);
                        d0_1 += dot(float4(b1 & 0x0Fu), x0);
                        d1_1 += dot(float4(b1 >> 4), x1);
                    }
                }
                float d1, m1, d2, m2;
                q4_k_scales(w0[b], j, d1, m1, d2, m2);
                a0 += fma(d1, d0_0, fma(-m1, s0, fma(d2, d1_0, -m2 * s1)));
                if (ok1) {
                    q4_k_scales(w1[b], j, d1, m1, d2, m2);
                    a1 += fma(d1, d0_1, fma(-m1, s0, fma(d2, d1_1, -m2 * s1)));
                }
            }
            tot0 = fma(a0, wgt, tot0);
            tot1 = fma(a1, wgt, tot1);
        }
        tot0 = simd_sum(tot0);
        tot1 = simd_sum(tot1);
        if (lane == 0u) {
            red[sg][0] = tot0;
            red[sg][1] = tot1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 2u && (r0 + lane) < dim) {
        res[ulong(tok) * dim + r0 + lane] += (red[0][lane] + red[1][lane]) + red[2][lane];
    }
}

kernel void mcpo_moe_dn_add_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_dn_exps [[buffer(1)]],
    device const block_q4_K *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint nb = n_ff >> 8;
    uint row = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (row >= dim) return;

    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * (topk + 1u);
    float tot = 0.0f;

    for (uint slot = 0u; slot <= topk; ++slot) {
        float wgt = ws[slot];
        device const float *xt = moe_act + (ulong(tok) * (topk + 1u) + slot) * n_ff;
        device const block_q4_K *wb = (slot < topk) ? (w_dn_exps + ulong(ids[slot]) * dim * nb) : w_dn_sh;
        device const block_q4_K *wr = wb + ulong(row) * nb;
        float a = 0.0f;
        for (uint b = 0u; b < nb; ++b) {
            uint xb = b * 256u + j * 64u + l;
            float4 x0 = *(device const float4 *)(xt + xb);
            float4 x1 = *(device const float4 *)(xt + xb + 32u);
            float s0 = (x0.x + x0.y) + (x0.z + x0.w);
            float s1 = (x1.x + x1.y) + (x1.z + x1.w);
            a += q4_k_lane_dot(wr[b], j, l, x0, x1, s0, s1);
        }
        tot += a * wgt;
    }
    tot = simd_sum(tot);
    if (lane == 0u) res[ulong(tok) * dim + row] += tot;
}

kernel void mcpo_moe_dn_add_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_dn_exps [[buffer(1)]],
    device const block_q8_0 *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint nb = n_ff >> 5;
    uint row = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (row >= dim) return;

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * (topk + 1u);
    float tot = 0.0f;

    for (uint slot = 0u; slot <= topk; ++slot) {
        float wgt = ws[slot];
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + slot) * n_ff);
        device const block_q8_0 *wb = (slot < topk) ? (w_dn_exps + ulong(ids[slot]) * dim * nb) : w_dn_sh;
        device const block_q8_0 *wr = wb + ulong(row) * nb;
        float a = 0.0f;
        for (uint b = ib; b < nb; b += 8u) {
            uint xi = b * 8u + iq * 2u;
            a += q8_quarter_dot(wr[b], iq, x4[xi], x4[xi + 1u]);
        }
        tot += a * wgt;
    }
    tot = simd_sum(tot);
    if (lane == 0u) res[ulong(tok) * dim + row] += tot;
}

kernel void mcpo_moe_dn_add_f16(
    constant uint *cfg [[buffer(0)]],
    device const half *w_dn_exps [[buffer(1)]],
    device const half *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint f4 = n_ff >> 2;
    uint row = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (row >= dim) return;

    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * (topk + 1u);
    float tot = 0.0f;
    for (uint slot = 0u; slot <= topk; ++slot) {
        float wgt = ws[slot];
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + slot) * n_ff);
        device const half4 *wb = (slot < topk) ? ((device const half4 *)w_dn_exps + ulong(ids[slot]) * dim * f4) : (device const half4 *)w_dn_sh;
        device const half4 *wr = wb + ulong(row) * f4;
        float a = 0.0f;
        for (uint i = lane; i < f4; i += 32u) a += dot(float4(wr[i]), x4[i]);
        tot += a * wgt;
    }
    tot = simd_sum(tot);
    if (lane == 0u) res[ulong(tok) * dim + row] += tot;
}

kernel void mcpo_moe_dn_add_bf16(
    constant uint *cfg [[buffer(0)]],
    device const bfloat *w_dn_exps [[buffer(1)]],
    device const bfloat *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint f4 = n_ff >> 2;
    uint row = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (row >= dim) return;
    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * (topk + 1u);
    float tot = 0.0f;
    for (uint slot = 0u; slot <= topk; ++slot) {
        float wgt = ws[slot];
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + slot) * n_ff);
        device const bfloat4 *wb = (slot < topk) ? ((device const bfloat4 *)w_dn_exps + ulong(ids[slot]) * dim * f4) : (device const bfloat4 *)w_dn_sh;
        device const bfloat4 *wr = wb + ulong(row) * f4;
        float a = 0.0f;
        for (uint i = lane; i < f4; i += 32u) a += dot(float4(wr[i]), x4[i]);
        tot += a * wgt;
    }
    tot = simd_sum(tot);
    if (lane == 0u) res[ulong(tok) * dim + row] += tot;
}

kernel void mcpo_moe_dn_add_f32(
    constant uint *cfg [[buffer(0)]],
    device const float *w_dn_exps [[buffer(1)]],
    device const float *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device float *res [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint f4 = n_ff >> 2;
    uint row = tgpig.x * 4u + sg;
    uint tok = tgpig.y;
    if (row >= dim) return;
    device const int *ids = top_ids + ulong(tok) * topk;
    device const float *ws = top_w + ulong(tok) * (topk + 1u);
    float tot = 0.0f;
    for (uint slot = 0u; slot <= topk; ++slot) {
        float wgt = ws[slot];
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + slot) * n_ff);
        device const float4 *wb = (slot < topk) ? ((device const float4 *)w_dn_exps + ulong(ids[slot]) * dim * f4) : (device const float4 *)w_dn_sh;
        device const float4 *wr = wb + ulong(row) * f4;
        float a = 0.0f;
        for (uint i = lane; i < f4; i += 32u) a += dot(wr[i], x4[i]);
        tot += a * wgt;
    }
    tot = simd_sum(tot);
    if (lane == 0u) res[ulong(tok) * dim + row] += tot;
}

kernel void mcpo_moe_dedup_small(
    constant uint *cfg [[buffer(0)]],
    device const int *top_ids [[buffer(1)]],
    device uint *n_uniq [[buffer(2)]],
    device int *u_exp [[buffer(3)]],
    device uint *u_mask [[buffer(4)]],
    device uint *u_slot [[buffer(5)]],
    device uint *ind_gu [[buffer(6)]],
    device uint *ind_dn [[buffer(7)]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint M = cfg[0];
    uint n_exp = cfg[1];
    uint topk = cfg[2];
    uint n_ff = cfg[3];
    uint dim = cfg[4];
    uint gu_tile_n = cfg[5];
    uint dn_tile_n = cfg[6];

    threadgroup uint masks[256];
    threadgroup uint slots_pack[256];
    if (tid < n_exp) {
        uint m = 0u;
        uint sp = 0u;
        for (uint t = 0u; t < M; ++t) {
            for (uint k = 0u; k < topk; ++k) {
                if (top_ids[t * topk + k] == int(tid)) {
                    m |= (1u << t);
                    sp |= (k << (t * 4u));
                }
            }
        }
        masks[tid] = m;
        slots_pack[tid] = sp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint nu = 0u;
        u_exp[0] = -1;
        u_mask[0] = (M == 32u) ? 0xFFFFFFFFu : ((1u << M) - 1u);
        for (uint t = 0u; t < M; ++t) u_slot[t] = topk;
        nu = 1u;
        for (uint e = 0u; e < n_exp; ++e) {
            uint m = masks[e];
            if (m != 0u) {
                u_exp[nu] = int(e);
                u_mask[nu] = m;
                uint sp = slots_pack[e];
                for (uint t = 0u; t < M; ++t) u_slot[nu * 8u + t] = (sp >> (t * 4u)) & 0x0Fu;
                nu++;
            }
        }
        n_uniq[0] = nu;
        ind_gu[0] = (n_ff + gu_tile_n - 1u) / gu_tile_n;
        ind_gu[1] = nu;
        ind_gu[2] = 1u;
        ind_dn[0] = (dim + dn_tile_n - 1u) / dn_tile_n;
        ind_dn[1] = nu;
        ind_dn[2] = 1u;
    }
}

kernel void mcpo_mm_moe_gu_dedup_q4a(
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
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;
    uint u = tgpig.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }
    if (cnt == 0u) return;

    threadgroup half As[2 * 1024];
    threadgroup float up_buf[2][128];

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
        uint strip = tgpig.x;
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
                g0 += q4a_dot16_ns(qg[qo], v0, v1, v2, v3, xsum, gd01.xy);
                g1 += q4a_dot16_ns(qg[qo + 4u], v0, v1, v2, v3, xsum, gd01.zw);
                u0 += q4a_dot16_ns(qu[qo], v0, v1, v2, v3, xsum, ud01.xy);
                u1 += q4a_dot16_ns(qu[qo + 4u], v0, v1, v2, v3, xsum, ud01.zw);
            }
            g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
            if (lane == 0u) {
                moe_act[out_base + r0] = silu_f(g0) * u0;
                if (ok1) moe_act[out_base + r0 + 1u] = silu_f(g1) * u1;
            }
        }
        return;
    }

    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    uint c = fc >> 1;
    uint is_up = sg >> 1u;
    uint rg = sg & 1u;
    uint r_base = tgpig.x * 32u + rg * 16u;
    uint strip = tgpig.x;
    uint lr0 = rg * 16u + fr;
    uint lr1 = lr0 + 8u;
    device const uchar *wb = is_up
        ? ((e >= 0) ? (w_up_exps + ulong(e) * exp_bytes) : w_up_sh)
        : ((e >= 0) ? (w_gate_exps + ulong(e) * exp_bytes) : w_gate_sh);
    bool valid_s = r_base < n_pad;
    device const uint4 *wq_s = (device const uint4 *)wb + (valid_s ? (ulong(strip) * ng * 64u) : 0ul);
    device const half2 *wd_s = (device const half2 *)(wb + ulong(n_pad) * (dim >> 1)) + (valid_s ? (ulong(strip) * ng * 32u) : 0ul);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < dim; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint r = idx >> 5u;
            uint q4 = idx & 31u;
            half4 v = (r < cnt)
                ? half4(*(device const float4 *)(x + ulong(toks[r]) * dim + k0 + (q4 << 2)))
                : half4(0.0h);
            uint cc = q4 >> 3u;
            uint j0 = (q4 & 7u) << 1;
            uint k_lo = cc << 1, k_hi = k_lo + 1u;
            cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        uint bi = (k0 >> 5) + c;
        uint g = bi >> 1, h32 = bi & 1u;
        uint4 q0 = wq_s[ulong(g) * 64u + lr0 * 2u + h32];
        uint4 q1 = wq_s[ulong(g) * 64u + lr1 * 2u + h32];
        half2 dm0 = wd_s[ulong(g) * 32u + lr0];
        half2 dm1 = wd_s[ulong(g) * 32u + lr1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0, W1;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint widx = j >> 2, shf = (j & 3u) << 3;
            half2 w0 = q4a_deq2_h2((q0[widx] >> shf) & 0xFFu, s0, m0);
            half2 w1 = q4a_deq2_h2((q1[widx] >> shf) & 0xFFu, s1, m1);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
            simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
        }
        buf ^= 1u;
    }

    if (is_up) {
        up_buf[rg][lane * 4u + 0u] = mc0.thread_elements()[0];
        up_buf[rg][lane * 4u + 1u] = mc0.thread_elements()[1];
        up_buf[rg][lane * 4u + 2u] = mc1.thread_elements()[0];
        up_buf[rg][lane * 4u + 3u] = mc1.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!is_up) {
        uint row0 = r_base + fr, row1 = r_base + 8u + fr;
        float u00 = up_buf[rg][lane * 4u + 0u];
        float u01 = up_buf[rg][lane * 4u + 1u];
        float u10 = up_buf[rg][lane * 4u + 2u];
        float u11 = up_buf[rg][lane * 4u + 3u];
        if (fc < cnt) {
            uint tok0 = toks[fc];
            uint sl0 = u_slot[u * 8u + tok0];
            ulong b0 = (ulong(tok0) * (topk + 1u) + sl0) * n_ff;
            if (row0 < n_ff) moe_act[b0 + row0] = silu_f(mc0.thread_elements()[0]) * u00;
            if (row1 < n_ff) moe_act[b0 + row1] = silu_f(mc1.thread_elements()[0]) * u10;
        }
        if (fc + 1u < cnt) {
            uint tok1 = toks[fc + 1u];
            uint sl1 = u_slot[u * 8u + tok1];
            ulong b1 = (ulong(tok1) * (topk + 1u) + sl1) * n_ff;
            if (row0 < n_ff) moe_act[b1 + row0] = silu_f(mc0.thread_elements()[1]) * u01;
            if (row1 < n_ff) moe_act[b1 + row1] = silu_f(mc1.thread_elements()[1]) * u11;
        }
    }
}

kernel void mcpo_mm_moe_dn_dedup_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn_exps [[buffer(1)]],
    device const uchar *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *u_exp [[buffer(4)]],
    device const uint *u_mask [[buffer(5)]],
    device const uint *u_slot [[buffer(6)]],
    device const float *top_w [[buffer(7)]],
    device float *slot_out [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * ng * 4u;
    uint u = tgpig.y;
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
    threadgroup half As[2 * 1024];

    if (cnt == 1u) {
        uint tok = toks[0], sl = slots[0];
        uint nb16 = n_ff >> 4;
        float wgt = top_w[ulong(tok) * (topk + 1u) + sl];
        device const uint2 *wq_all = (device const uint2 *)wb;
        device const half2 *wd_all = (device const half2 *)(wb + ulong(n_pad) * (n_ff >> 1));
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + sl) * n_ff);
        const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
        ulong out_base = (ulong(tok) * (topk + 1u) + sl) * dim;
        uint r_sg = tgpig.x * 64u + sg * 16u;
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
                a0 += q4a_dot16_ns(wq[qo], v0, v1, v2, v3, xsum, d01.xy);
                a1 += q4a_dot16_ns(wq[qo + 4u], v0, v1, v2, v3, xsum, d01.zw);
                a2 += q4a_dot16_ns(wq[qo + 8u], v0, v1, v2, v3, xsum, d23.xy);
                a3 += q4a_dot16_ns(wq[qo + 12u], v0, v1, v2, v3, xsum, d23.zw);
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

    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    uint c = fc >> 1;
    uint r_base = (tgpig.x * 4u + sg) * 16u;
    uint strip = r_base >> 5;
    uint lr0 = (r_base & 31u) + fr;
    uint lr1 = lr0 + 8u;
    bool valid_s = r_base < n_pad;
    device const uint4 *wq_s = (device const uint4 *)wb + (valid_s ? (ulong(strip) * ng * 64u) : 0ul);
    device const half2 *wd_s = (device const half2 *)(wb + ulong(n_pad) * (n_ff >> 1)) + (valid_s ? (ulong(strip) * ng * 32u) : 0ul);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < n_ff; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint r = idx >> 5u;
            uint q4 = idx & 31u;
            half4 v = (r < cnt)
                ? half4(*(device const float4 *)(moe_act + (ulong(toks[r]) * (topk + 1u) + slots[r]) * n_ff + k0 + (q4 << 2)))
                : half4(0.0h);
            uint cc = q4 >> 3u;
            uint j0 = (q4 & 7u) << 1;
            uint k_lo = cc << 1, k_hi = k_lo + 1u;
            cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        uint bi = (k0 >> 5) + c;
        uint g = bi >> 1, h32 = bi & 1u;
        uint4 q0 = wq_s[ulong(g) * 64u + lr0 * 2u + h32];
        uint4 q1 = wq_s[ulong(g) * 64u + lr1 * 2u + h32];
        half2 dm0 = wd_s[ulong(g) * 32u + lr0];
        half2 dm1 = wd_s[ulong(g) * 32u + lr1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0, W1;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint widx = j >> 2, shf = (j & 3u) << 3;
            half2 w0 = q4a_deq2_h2((q0[widx] >> shf) & 0xFFu, s0, m0);
            half2 w1 = q4a_deq2_h2((q1[widx] >> shf) & 0xFFu, s1, m1);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
            simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
        }
        buf ^= 1u;
    }

    uint row0 = r_base + fr, row1 = r_base + 8u + fr;
    if (fc < cnt) {
        uint tok0 = toks[fc], sl0 = slots[fc];
        float w0 = top_w[ulong(tok0) * (topk + 1u) + sl0];
        ulong o0 = (ulong(tok0) * (topk + 1u) + sl0) * dim;
        if (row0 < dim) slot_out[o0 + row0] = mc0.thread_elements()[0] * w0;
        if (row1 < dim) slot_out[o0 + row1] = mc1.thread_elements()[0] * w0;
    }
    if (fc + 1u < cnt) {
        uint tok1 = toks[fc + 1u], sl1 = slots[fc + 1u];
        float w1 = top_w[ulong(tok1) * (topk + 1u) + sl1];
        ulong o1 = (ulong(tok1) * (topk + 1u) + sl1) * dim;
        if (row0 < dim) slot_out[o1 + row0] = mc0.thread_elements()[1] * w1;
        if (row1 < dim) slot_out[o1 + row1] = mc1.thread_elements()[1] * w1;
    }
}

kernel void mcpo_moe_gu_dedup_q4a(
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
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint nb = dim >> 5;
    uint ng = dim >> 6;
    uint n_pad = (n_ff + 31u) & ~31u;
    uint d4 = dim >> 2;
    ulong exp_bytes = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * ng * 4u;
    uint u = tgpig.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;
    uint st = r0 >> 5, lr = r0 & 31u;

    device const uchar *wg = (e >= 0) ? (w_gate_exps + ulong(e) * exp_bytes) : w_gate_sh;
    device const uchar *wu = (e >= 0) ? (w_up_exps + ulong(e) * exp_bytes) : w_up_sh;
    device const uint *wgq = (device const uint *)wg + ulong(st) * ng * 256u + lr * 8u;
    device const half2 *wgd = (device const half2 *)(wg + ulong(n_pad) * (dim >> 1)) + ulong(st) * ng * 32u + lr;
    device const uint *wuq = (device const uint *)wu + ulong(st) * ng * 256u + lr * 8u;
    device const half2 *wud = (device const half2 *)(wu + ulong(n_pad) * (dim >> 1)) + ulong(st) * ng * 32u + lr;
    device const float4 *x4 = (device const float4 *)x;

    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float g0[8], g1[8], u0[8], u1[8];
    for (uint i = 0u; i < cnt; ++i) { g0[i] = 0.0f; g1[i] = 0.0f; u0[i] = 0.0f; u1[i] = 0.0f; }

    for (uint b = ib; b < nb; b += 8u) {
        uint bg = b >> 1;
        ulong qi = ulong(bg) * 256u + (b & 1u) * 4u + iq;
        ulong di = ulong(bg) * 32u;
        uint qg0 = wgq[qi];
        half4 dg01 = *(device const half4 *)(wgd + di);
        uint qu0 = wuq[qi];
        half4 du01 = *(device const half4 *)(wud + di);
        uint qg1 = wgq[qi + 8u];
        uint qu1 = wuq[qi + 8u];
        uint xi = (b << 3) + (iq << 1);
        for (uint i = 0u; i < cnt; ++i) {
            uint tok = toks[i];
            float4 x0 = x4[ulong(tok) * d4 + xi];
            float4 x1 = x4[ulong(tok) * d4 + xi + 1u];
            g0[i] += q4a_dot8_h(qg0, x0, x1, dg01.xy);
            u0[i] += q4a_dot8_h(qu0, x0, x1, du01.xy);
            if (ok1) {
                g1[i] += q4a_dot8_h(qg1, x0, x1, dg01.zw);
                u1[i] += q4a_dot8_h(qu1, x0, x1, du01.zw);
            }
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float sg0 = simd_sum(g0[i]), su0 = simd_sum(u0[i]);
        float sg1 = simd_sum(g1[i]), su1 = simd_sum(u1[i]);
        if (lane == 0u) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            ulong off = (ulong(tok) * (topk + 1u) + sl) * n_ff + r0;
            moe_act[off] = silu_f(sg0) * su0;
            if (ok1) moe_act[off + 1u] = silu_f(sg1) * su1;
        }
    }
}

kernel void mcpo_moe_dn_dedup_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *w_dn_exps [[buffer(1)]],
    device const uchar *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *u_exp [[buffer(4)]],
    device const uint *u_mask [[buffer(5)]],
    device const uint *u_slot [[buffer(6)]],
    device const float *top_w [[buffer(7)]],
    device float *slot_out [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint nb = n_ff >> 5;
    uint ng = n_ff >> 6;
    uint n_pad = (dim + 31u) & ~31u;
    ulong exp_bytes = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * ng * 4u;
    uint u = tgpig.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint row = tgpig.x * 4u + sg;
    if (row >= dim) return;
    uint st = row >> 5, lr = row & 31u;

    device const uchar *wb = (e >= 0) ? (w_dn_exps + ulong(e) * exp_bytes) : w_dn_sh;
    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }

    float acc[8];
    for (uint i = 0u; i < cnt; ++i) acc[i] = 0.0f;

    if (n_ff == 512u) {
        uint bg = lane >> 2, sub = lane & 3u;
        uint xi4 = lane << 2;
        uint2 q2 = ((device const uint2 *)wb)[ulong(st) * 8u * 128u + ulong(bg) * 128u + lr * 4u + sub];
        half2 dm = ((device const half2 *)(wb + ulong(n_pad) * 256u))[ulong(st) * 8u * 32u + ulong(bg) * 32u + lr];
        for (uint i = 0u; i < cnt; ++i) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + sl) * 512u) + xi4;
            acc[i] = q4a_dot16_h(q2, x4[0], x4[1], x4[2], x4[3], dm);
        }
    } else {
        uint ib = lane >> 2;
        uint iq = lane & 3u;
        device const uint *wq_s = (device const uint *)wb + ulong(st) * ng * 256u + lr * 8u;
        device const half2 *wd_s = (device const half2 *)(wb + ulong(n_pad) * (n_ff >> 1)) + ulong(st) * ng * 32u + lr;
        for (uint b = ib; b < nb; b += 8u) {
            uint g = b >> 1;
            uint q = wq_s[ulong(g) * 256u + (b & 1u) * 4u + iq];
            half2 dm = wd_s[ulong(g) * 32u];
            uint xi = (b << 3) + (iq << 1);
            for (uint i = 0u; i < cnt; ++i) {
                uint tok = toks[i];
                uint sl = u_slot[u * 8u + tok];
                device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + sl) * n_ff);
                acc[i] += q4a_dot8_h(q, x4[xi], x4[xi + 1u], dm);
            }
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0u) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            float wgt = top_w[ulong(tok) * (topk + 1u) + sl];
            slot_out[(ulong(tok) * (topk + 1u) + sl) * dim + row] = s * wgt;
        }
    }
}

kernel void mcpo_moe_gu_dedup_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q4_K *w_gate_exps [[buffer(1)]],
    device const block_q4_K *w_up_exps [[buffer(2)]],
    device const block_q4_K *w_gate_sh [[buffer(3)]],
    device const block_q4_K *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *u_exp [[buffer(6)]],
    device const uint *u_mask [[buffer(7)]],
    device const uint *u_slot [[buffer(8)]],
    device float *moe_act [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint nb = dim >> 8;
    uint u = tgpig.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;

    device const block_q4_K *wgb = (e >= 0) ? (w_gate_exps + ulong(e) * n_ff * nb) : w_gate_sh;
    device const block_q4_K *wub = (e >= 0) ? (w_up_exps + ulong(e) * n_ff * nb) : w_up_sh;
    device const block_q4_K *wg0 = wgb + ulong(r0) * nb;
    device const block_q4_K *wg1 = ok1 ? (wg0 + nb) : wg0;
    device const block_q4_K *wu0 = wub + ulong(r0) * nb;
    device const block_q4_K *wu1 = ok1 ? (wu0 + nb) : wu0;

    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }

    uint j = lane >> 3;
    uint l = (lane & 7u) * 4u;
    float g0[8], g1[8], u0[8], u1[8];
    for (uint i = 0u; i < cnt; ++i) { g0[i] = 0.0f; g1[i] = 0.0f; u0[i] = 0.0f; u1[i] = 0.0f; }

    for (uint b = 0u; b < nb; ++b) {
        uint xb = b * 256u + j * 64u + l;
        for (uint i = 0u; i < cnt; ++i) {
            device const float *xt = x + ulong(toks[i]) * dim + xb;
            float4 x0 = *(device const float4 *)(xt);
            float4 x1 = *(device const float4 *)(xt + 32u);
            float s0 = (x0.x + x0.y) + (x0.z + x0.w);
            float s1 = (x1.x + x1.y) + (x1.z + x1.w);
            g0[i] += q4_k_lane_dot(wg0[b], j, l, x0, x1, s0, s1);
            u0[i] += q4_k_lane_dot(wu0[b], j, l, x0, x1, s0, s1);
            if (ok1) {
                g1[i] += q4_k_lane_dot(wg1[b], j, l, x0, x1, s0, s1);
                u1[i] += q4_k_lane_dot(wu1[b], j, l, x0, x1, s0, s1);
            }
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float sg0 = simd_sum(g0[i]), su0 = simd_sum(u0[i]);
        float sg1 = simd_sum(g1[i]), su1 = simd_sum(u1[i]);
        if (lane == 0u) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            ulong off = (ulong(tok) * (topk + 1u) + sl) * n_ff + r0;
            moe_act[off] = silu_f(sg0) * su0;
            if (ok1) moe_act[off + 1u] = silu_f(sg1) * su1;
        }
    }
}

kernel void mcpo_moe_dn_dedup_q6_k(
    constant uint *cfg [[buffer(0)]],
    device const block_q6_K *w_dn_exps [[buffer(1)]],
    device const block_q6_K *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *u_exp [[buffer(4)]],
    device const uint *u_mask [[buffer(5)]],
    device const uint *u_slot [[buffer(6)]],
    device const float *top_w [[buffer(7)]],
    device float *slot_out [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint nb = n_ff >> 8;
    uint u = tgpig.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint row = tgpig.x * 4u + sg;
    if (row >= dim) return;

    device const block_q6_K *wb = (e >= 0) ? (w_dn_exps + ulong(e) * dim * nb) : w_dn_sh;
    device const block_q6_K *wr = wb + ulong(row) * nb;
    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }

    uint half_idx = lane >> 4;
    uint l = (lane & 15u) * 2u;
    float acc[8];
    for (uint i = 0u; i < cnt; ++i) acc[i] = 0.0f;

    for (uint b = 0u; b < nb; ++b) {
        device const block_q6_K &blk = wr[b];
        uint xb = b * 256u + half_idx * 128u + l;
        for (uint i = 0u; i < cnt; ++i) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            device const float *xp = moe_act + (ulong(tok) * (topk + 1u) + sl) * n_ff + xb;
            float2 x0 = *(device const float2 *)(xp);
            float2 x1 = *(device const float2 *)(xp + 32u);
            float2 x2 = *(device const float2 *)(xp + 64u);
            float2 x3 = *(device const float2 *)(xp + 96u);
            acc[i] += q6_k_lane8_dot(blk, half_idx, l, x0, x1, x2, x3);
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0u) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            float wgt = top_w[ulong(tok) * (topk + 1u) + sl];
            slot_out[(ulong(tok) * (topk + 1u) + sl) * dim + row] = s * wgt;
        }
    }
}

kernel void mcpo_moe_gu_dedup_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_gate_exps [[buffer(1)]],
    device const block_q8_0 *w_up_exps [[buffer(2)]],
    device const block_q8_0 *w_gate_sh [[buffer(3)]],
    device const block_q8_0 *w_up_sh [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device const int *u_exp [[buffer(6)]],
    device const uint *u_mask [[buffer(7)]],
    device const uint *u_slot [[buffer(8)]],
    device float *moe_act [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_ff = cfg[0];
    uint dim = cfg[1];
    uint topk = cfg[2];
    uint nb = dim >> 5;
    uint d4 = dim >> 2;
    uint u = tgpig.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = (tgpig.x * 4u + sg) * 2u;
    if (r0 >= n_ff) return;
    bool ok1 = (r0 + 1u) < n_ff;

    device const block_q8_0 *wgb = (e >= 0) ? (w_gate_exps + ulong(e) * n_ff * nb) : w_gate_sh;
    device const block_q8_0 *wub = (e >= 0) ? (w_up_exps + ulong(e) * n_ff * nb) : w_up_sh;
    device const block_q8_0 *wg0 = wgb + ulong(r0) * nb;
    device const block_q8_0 *wg1 = ok1 ? (wg0 + nb) : wg0;
    device const block_q8_0 *wu0 = wub + ulong(r0) * nb;
    device const block_q8_0 *wu1 = ok1 ? (wu0 + nb) : wu0;
    device const float4 *x4 = (device const float4 *)x;

    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float g0[8], g1[8], u0[8], u1[8];
    for (uint i = 0u; i < cnt; ++i) { g0[i] = 0.0f; g1[i] = 0.0f; u0[i] = 0.0f; u1[i] = 0.0f; }

    for (uint b = ib; b < nb; b += 8u) {
        uint xi = b * 8u + iq * 2u;
        for (uint i = 0u; i < cnt; ++i) {
            uint tok = toks[i];
            float4 x0 = x4[ulong(tok) * d4 + xi];
            float4 x1 = x4[ulong(tok) * d4 + xi + 1u];
            g0[i] += q8_quarter_dot(wg0[b], iq, x0, x1);
            u0[i] += q8_quarter_dot(wu0[b], iq, x0, x1);
            if (ok1) {
                g1[i] += q8_quarter_dot(wg1[b], iq, x0, x1);
                u1[i] += q8_quarter_dot(wu1[b], iq, x0, x1);
            }
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float sg0 = simd_sum(g0[i]), su0 = simd_sum(u0[i]);
        float sg1 = simd_sum(g1[i]), su1 = simd_sum(u1[i]);
        if (lane == 0u) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            ulong off = (ulong(tok) * (topk + 1u) + sl) * n_ff + r0;
            moe_act[off] = silu_f(sg0) * su0;
            if (ok1) moe_act[off + 1u] = silu_f(sg1) * su1;
        }
    }
}

kernel void mcpo_moe_dn_dedup_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const block_q8_0 *w_dn_exps [[buffer(1)]],
    device const block_q8_0 *w_dn_sh [[buffer(2)]],
    device const float *moe_act [[buffer(3)]],
    device const int *u_exp [[buffer(4)]],
    device const uint *u_mask [[buffer(5)]],
    device const uint *u_slot [[buffer(6)]],
    device const float *top_w [[buffer(7)]],
    device float *slot_out [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    uint n_ff = cfg[1];
    uint topk = cfg[2];
    uint nb = n_ff >> 5;
    uint u = tgpig.y;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint row = tgpig.x * 4u + sg;
    if (row >= dim) return;

    device const block_q8_0 *wb = (e >= 0) ? (w_dn_exps + ulong(e) * dim * nb) : w_dn_sh;
    device const block_q8_0 *wr = wb + ulong(row) * nb;
    uint toks[8];
    uint cnt = 0u;
    uint mm = mask;
    while (mm) { toks[cnt++] = ctz(mm); mm &= mm - 1u; }

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float acc[8];
    for (uint i = 0u; i < cnt; ++i) acc[i] = 0.0f;

    for (uint b = ib; b < nb; b += 8u) {
        uint xi = b * 8u + iq * 2u;
        for (uint i = 0u; i < cnt; ++i) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(tok) * (topk + 1u) + sl) * n_ff);
            acc[i] += q8_quarter_dot(wr[b], iq, x4[xi], x4[xi + 1u]);
        }
    }
    for (uint i = 0u; i < cnt; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0u) {
            uint tok = toks[i];
            uint sl = u_slot[u * 8u + tok];
            float wgt = top_w[ulong(tok) * (topk + 1u) + sl];
            slot_out[(ulong(tok) * (topk + 1u) + sl) * dim + row] = s * wgt;
        }
    }
}

kernel void mcpo_argmax_stage1(
    constant uint *cfg [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    device float *p_vals [[buffer(2)]],
    device int *p_idxs [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 n_tgs [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort2 tg_size [[threads_per_threadgroup]])
{
    uint n = cfg[0];
    uint row = tgpig.y;
    device const float *lg = logits + ulong(row) * n;
    uint chunk = (n + n_tgs.x - 1u) / n_tgs.x;
    uint start = tgpig.x * chunk;
    uint end = min(start + chunk, n);
    float bv = -INFINITY;
    int bi = 0;
    for (uint i = start + tid; i < end; i += tg_size.x) {
        float v = lg[i];
        if (v > bv) { bv = v; bi = int(i); }
    }
    float sm = simd_max(bv);
    uint win = ctz(uint((simd_vote::vote_t)simd_ballot(bv == sm)));
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == win) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float best = sv[0];
        int idx = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > best || (sv[s] == best && si[s] < idx)) { best = sv[s]; idx = si[s]; }
        }
        p_vals[ulong(row) * n_tgs.x + tgpig.x] = best;
        p_idxs[ulong(row) * n_tgs.x + tgpig.x] = idx;
    }
}

kernel void mcpo_argmax_stage2(
    constant uint *cfg [[buffer(0)]],
    device const float *p_vals [[buffer(1)]],
    device const int *p_idxs [[buffer(2)]],
    device int *out_tok [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_parts = cfg[0];
    device const float *pv = p_vals + ulong(row) * n_parts;
    device const int *pi = p_idxs + ulong(row) * n_parts;
    float best = -INFINITY;
    int bi = 0;
    for (uint j = tid; j < n_parts; j += 256u) {
        float v = pv[j];
        int i = pi[j];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) { sv[sg] = best; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float fb = sv[0];
        int fi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > fb || (sv[s] == fb && si[s] < fi)) { fb = sv[s]; fi = si[s]; }
        }
        out_tok[row] = fi;
    }
}

template <typename Loader>
static inline void mcpo_gemm_64x64_body(
    uint M, uint N, uint K, uint add_res,
    device const float *X, device const uchar *W, device float *Y,
    threadgroup float4 *smem_f4,
    uint2 tgpig, ushort tid, ushort simd)
{
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    Loader ldr(W, N, K, row_g, tid & 1u);
    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        ldr.load(b, h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32u + q_x * 8u);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }

    if (!add_res && m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, ulong2(0), false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64u, ulong2(0), false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tg = half_m ? tok_g1 : tok_g0;
            if (tg < M) {
                uint cb = q_x * 16u;
                device float *yp = Y + ulong(tg) * N + n0 + cb;
                threadgroup const float *sp = sc + r_x0 * 64u + cb;
                for (uint dc = 0u; dc < 16u; ++dc) {
                    if (n0 + cb + dc < N) {
                        if (add_res) yp[dc] += sp[dc];
                        else yp[dc] = sp[dc];
                    }
                }
            }
        }
    }
}

kernel void mcpo_gemm_q4a_m3(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const uchar *W [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    mcpo_gemm_64x64_body<LoaderQ4A>(cfg[0], cfg[1], cfg[2], cfg[3], X, W, Y, smem_f4, tgpig, tid, simd);
}

kernel void mcpo_gemm_q4_k_m3(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const uchar *W [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    mcpo_gemm_64x64_body<LoaderQ4K>(cfg[0], cfg[1], cfg[2], cfg[3], X, W, Y, smem_f4, tgpig, tid, simd);
}

kernel void mcpo_gemm_q6_k_m3(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const uchar *W [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    mcpo_gemm_64x64_body<LoaderQ6K>(cfg[0], cfg[1], cfg[2], cfg[3], X, W, Y, smem_f4, tgpig, tid, simd);
}

kernel void mcpo_gemm_q8_0_m3(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const uchar *W [[buffer(2)]],
    device float *Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    mcpo_gemm_64x64_body<LoaderQ8>(cfg[0], cfg[1], cfg[2], cfg[3], X, W, Y, smem_f4, tgpig, tid, simd);
}

kernel void mcpo_gemm_f16_m3(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], has_bias = cfg[3], add_res = cfg[4];
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint nb = (K + 31u) >> 5;
    bool k_vec = ((K & 3u) == 0u);
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup half *sa = (threadgroup half *)smem_f4;
    threadgroup half *sb = sa + 2048u;

    device const half *w_row = W + ulong(row_g) * K;
    for (uint b = 0u; b < nb; ++b) {
        half4 w0 = half4(0.0h), w1 = half4(0.0h), w2 = half4(0.0h), w3 = half4(0.0h);
        uint ks = b * 32u + h_w;
        if (k_vec && ks + 16u <= K) {
            device const half4 *wp = (device const half4 *)(w_row + ks);
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
        } else {
            w0 = half4(ks +  0u < K ? w_row[ks +  0u] : 0.0h, ks +  1u < K ? w_row[ks +  1u] : 0.0h,
                       ks +  2u < K ? w_row[ks +  2u] : 0.0h, ks +  3u < K ? w_row[ks +  3u] : 0.0h);
            w1 = half4(ks +  4u < K ? w_row[ks +  4u] : 0.0h, ks +  5u < K ? w_row[ks +  5u] : 0.0h,
                       ks +  6u < K ? w_row[ks +  6u] : 0.0h, ks +  7u < K ? w_row[ks +  7u] : 0.0h);
            w2 = half4(ks +  8u < K ? w_row[ks +  8u] : 0.0h, ks +  9u < K ? w_row[ks +  9u] : 0.0h,
                       ks + 10u < K ? w_row[ks + 10u] : 0.0h, ks + 11u < K ? w_row[ks + 11u] : 0.0h);
            w3 = half4(ks + 12u < K ? w_row[ks + 12u] : 0.0h, ks + 13u < K ? w_row[ks + 13u] : 0.0h,
                       ks + 14u < K ? w_row[ks + 14u] : 0.0h, ks + 15u < K ? w_row[ks + 15u] : 0.0h);
        }
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        uint kx = b * 32u + q_x * 8u;
        if (k_vec && kx + 8u <= K) {
            if (ok0) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + kx);
                x0a = half4(xp[0]); x0b = half4(xp[1]);
            }
            if (ok1) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + kx);
                x1a = half4(xp[0]); x1b = half4(xp[1]);
            }
        } else {
            if (ok0) {
                device const float *xp = X + ulong(tok_g0) * K;
                x0a = half4(kx + 0u < K ? xp[kx + 0u] : 0.0f, kx + 1u < K ? xp[kx + 1u] : 0.0f,
                            kx + 2u < K ? xp[kx + 2u] : 0.0f, kx + 3u < K ? xp[kx + 3u] : 0.0f);
                x0b = half4(kx + 4u < K ? xp[kx + 4u] : 0.0f, kx + 5u < K ? xp[kx + 5u] : 0.0f,
                            kx + 6u < K ? xp[kx + 6u] : 0.0f, kx + 7u < K ? xp[kx + 7u] : 0.0f);
            }
            if (ok1) {
                device const float *xp = X + ulong(tok_g1) * K;
                x1a = half4(kx + 0u < K ? xp[kx + 0u] : 0.0f, kx + 1u < K ? xp[kx + 1u] : 0.0f,
                            kx + 2u < K ? xp[kx + 2u] : 0.0f, kx + 3u < K ? xp[kx + 3u] : 0.0f);
                x1b = half4(kx + 4u < K ? xp[kx + 4u] : 0.0f, kx + 5u < K ? xp[kx + 5u] : 0.0f,
                            kx + 6u < K ? xp[kx + 6u] : 0.0f, kx + 7u < K ? xp[kx + 7u] : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sa4 = (threadgroup half4 *)(sa + r_w * 32u + h_w);
        sa4[0] = w0; sa4[1] = w1; sa4[2] = w2; sa4[3] = w3;
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + r_x0 * 32u + q_x * 8u);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + (r_x0 + 32u) * 32u + q_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            uint k_off = ik * 8u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], sa + (sgc * 32u + i * 8u) * 32u + k_off, 32u, ulong2(0), true);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], sb + (sgr * 32u + j * 8u) * 32u + k_off, 32u, ulong2(0), false);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
        }
    }

    if (!has_bias && !add_res && FC_EPILOGUE == 0u && m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, ulong2(0), false);
        }
    } else {
        ushort fr = mma_fm(lane), fc = mma_fn(lane);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint c0 = n0 + sgc * 32u + i * 8u + fc;
            bool okc0 = (c0 < N), okc1 = ((c0 + 1u) < N);
            float bv0 = (has_bias && okc0) ? Bias[c0] : 0.0f;
            float bv1 = (has_bias && okc1) ? Bias[c0 + 1u] : 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint r = m0 + sgr * 32u + j * 8u + fr;
                if (r < M) {
                    float v0 = apply_epilogue(mc[j * 4u + i].thread_elements()[0], bv0);
                    float v1 = apply_epilogue(mc[j * 4u + i].thread_elements()[1], bv1);
                    device float *yp = Y + ulong(r) * N + c0;
                    if (add_res) {
                        if (okc0) yp[0] += v0;
                        if (okc1) yp[1] += v1;
                    } else {
                        if (okc0) yp[0] = v0;
                        if (okc1) yp[1] = v1;
                    }
                }
            }
        }
    }
}

kernel void mcpo_gemm_f16_m3_32(
    constant uint *cfg [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device float *Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], has_bias = cfg[3], add_res = cfg[4];
    uint n0 = tgpig.x * 32u, m0 = tgpig.y * 32u;
    uint nb = (K + 31u) >> 5;
    bool k_vec = ((K & 3u) == 0u);
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint rl = tid >> 2, ql = tid & 3u;
    uint row_g = min(n0 + rl, N - 1u);
    uint tok_g = m0 + rl;
    bool ok_tok = (tok_g < M);

    simdgroup_float8x8 mc[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half sa[2][1024];
    threadgroup half sb[2][1024];
    device const half *w_row = W + ulong(row_g) * K;
    uint buf = 0u;

    for (uint b = 0u; b < nb; ++b) {
        uint k_off = b * 32u + ql * 8u;
        half4 w0 = half4(0.0h), w1 = half4(0.0h);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (k_vec && k_off + 8u <= K) {
            device const half4 *wp = (device const half4 *)(w_row + k_off);
            w0 = wp[0]; w1 = wp[1];
            if (ok_tok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * K + k_off);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
        } else {
            w0 = half4(k_off + 0u < K ? w_row[k_off + 0u] : 0.0h, k_off + 1u < K ? w_row[k_off + 1u] : 0.0h,
                       k_off + 2u < K ? w_row[k_off + 2u] : 0.0h, k_off + 3u < K ? w_row[k_off + 3u] : 0.0h);
            w1 = half4(k_off + 4u < K ? w_row[k_off + 4u] : 0.0h, k_off + 5u < K ? w_row[k_off + 5u] : 0.0h,
                       k_off + 6u < K ? w_row[k_off + 6u] : 0.0h, k_off + 7u < K ? w_row[k_off + 7u] : 0.0h);
            if (ok_tok) {
                device const float *xp = X + ulong(tok_g) * K;
                x0 = half4(k_off + 0u < K ? xp[k_off + 0u] : 0.0f, k_off + 1u < K ? xp[k_off + 1u] : 0.0f,
                           k_off + 2u < K ? xp[k_off + 2u] : 0.0f, k_off + 3u < K ? xp[k_off + 3u] : 0.0f);
                x1 = half4(k_off + 4u < K ? xp[k_off + 4u] : 0.0f, k_off + 5u < K ? xp[k_off + 5u] : 0.0f,
                           k_off + 6u < K ? xp[k_off + 6u] : 0.0f, k_off + 7u < K ? xp[k_off + 7u] : 0.0f);
            }
        }
        threadgroup half4 *sa4 = (threadgroup half4 *)(sa[buf] + rl * 32u + ql * 8u);
        threadgroup half4 *sb4 = (threadgroup half4 *)(sb[buf] + rl * 32u + ql * 8u);
        sa4[0] = w0; sa4[1] = w1;
        sb4[0] = x0; sb4[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            uint kk = ik * 8u;
            simdgroup_load(ma0, sa[buf] + (sgc * 16u + 0u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_load(ma1, sa[buf] + (sgc * 16u + 8u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_load(mb0, sb[buf] + (sgr * 16u + 0u) * 32u + kk, 32u, ulong2(0), false);
            simdgroup_load(mb1, sb[buf] + (sgr * 16u + 8u) * 32u + kk, 32u, ulong2(0), false);
            simdgroup_multiply_accumulate(mc[0], mb0, ma0, mc[0]);
            simdgroup_multiply_accumulate(mc[1], mb0, ma1, mc[1]);
            simdgroup_multiply_accumulate(mc[2], mb1, ma0, mc[2]);
            simdgroup_multiply_accumulate(mc[3], mb1, ma1, mc[3]);
        }
        buf ^= 1u;
    }

    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint c0 = n0 + sgc * 16u + i * 8u + fc;
        bool okc0 = (c0 < N), okc1 = ((c0 + 1u) < N);
        float bv0 = (has_bias && okc0) ? Bias[c0] : 0.0f;
        float bv1 = (has_bias && okc1) ? Bias[c0 + 1u] : 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint r = m0 + sgr * 16u + j * 8u + fr;
            if (r < M) {
                float v0 = apply_epilogue(mc[j * 2u + i].thread_elements()[0], bv0);
                float v1 = apply_epilogue(mc[j * 2u + i].thread_elements()[1], bv1);
                device float *yp = Y + ulong(r) * N + c0;
                if (add_res) {
                    if (okc0) yp[0] += v0;
                    if (okc1) yp[1] += v1;
                } else {
                    if (okc0) yp[0] = v0;
                    if (okc1) yp[1] = v1;
                }
            }
        }
    }
}

kernel void mcpo_moe_bucket_tiles(
    constant uint *cfg [[buffer(0)]],
    device const int *top_ids [[buffer(1)]],
    device uint *b_tok [[buffer(2)]],
    device uint *b_slot [[buffer(3)]],
    device uint4 *work_tiles [[buffer(4)]],
    device uint *ind_gu [[buffer(5)]],
    device uint *ind_dn [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint M = cfg[0];
    uint n_exp = cfg[1];
    uint topk = cfg[2];
    uint n_ff = cfg[3];
    uint dim = cfg[4];
    uint dn_tile_n = cfg[5];

    threadgroup atomic_uint cnt[256];
    threadgroup atomic_uint cur[256];
    threadgroup uint off_tg[256];

    if (tid < 256u) atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = M * topk;
    for (uint i = tid; i < total; i += 256u) {
        int e = top_ids[i];
        if (e >= 0 && uint(e) < n_exp) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint n_tiles = 0u;
        for (uint e = 0u; e < n_exp; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off_tg[e] = acc;
            for (uint tb = 0u; tb < c; tb += 32u) {
                work_tiles[n_tiles++] = uint4(e, acc + tb, min(32u, c - tb), 0u);
            }
            acc += c;
        }
        ind_gu[0] = (n_ff + 31u) / 32u;
        ind_gu[1] = n_tiles;
        ind_gu[2] = 1u;
        ind_dn[0] = (dim + dn_tile_n - 1u) / dn_tile_n;
        ind_dn[1] = n_tiles;
        ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_exp) atomic_store_explicit(&cur[tid], off_tg[tid], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        int e = top_ids[i];
        if (e >= 0 && uint(e) < n_exp) {
            uint dst = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
            b_tok[dst] = i / topk;
            b_slot[dst] = i % topk;
        }
    }
}

template <typename Loader>
static inline void mcpo_pf_moe_gu_body(
    uint n_ff, uint dim, uint topk, ulong exp_bytes,
    device const uchar *w_gate_exps, device const uchar *w_up_exps,
    device const float *cur, device const uint *b_tok, device const uint *b_slot,
    device const uint4 *work_tiles, device float *moe_act,
    threadgroup float4 *smem_f4, threadgroup uint *tg_tok, threadgroup uint *tg_slot,
    uint2 tgpig, ushort tid, ushort simd)
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 32u;
    uint nb = dim >> 5;
    device const uchar *gb = w_gate_exps + ulong(e) * exp_bytes;
    device const uchar *ub = w_up_exps + ulong(e) * exp_bytes;

    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint is_ub = tid >> 6;
    uint r_w = (tid >> 1) & 31u;
    uint h_w = (tid & 1u) * 16u;
    uint row_g = min(n0 + r_w, n_ff - 1u);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    bool tok_ok = (r_x < tile_n);
    uint tok_a = tok_ok ? tg_tok[r_x] : 0u;
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4u + im_x;
    bool is_up = (simd >= 2u);
    uint sgr = simd & 1u;

    Loader ldr(is_ub ? ub : gb, n_ff, dim, row_g, tid & 1u);

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sag = (threadgroup half *)smem;
    threadgroup half *sau = (threadgroup half *)(smem + 2048u);
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);
    threadgroup half *sa_wr = is_ub ? sau : sag;
    threadgroup half *sa_rd = is_up ? sau : sag;

    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        ldr.load(b, h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h);
        if (tok_ok) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_a) * dim + b * 32u + q_x * 8u);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa_wr + ((k >> 3) * 4u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa_rd;
        threadgroup const half *lsmb = sb + sgr * 2u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8u, ulong2(0), false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
            lsma += 4u * 64u; lsmb += 4u * 64u;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *scg = (threadgroup float *)smem;
    threadgroup float *scu = (threadgroup float *)(smem + 4096u);
    threadgroup float *sc_my = is_up ? scu : scg;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        simdgroup_store(mc[i], sc_my + (sgr * 16u + (i >> 2) * 8u) * 32u + (i & 3u) * 8u, 32u, ulong2(0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tok_ok) {
        uint sl = tg_slot[r_x];
        uint c0 = q_x * 8u;
        if (n0 + c0 + 8u <= n_ff) {
            threadgroup const float4 *gp = (threadgroup const float4 *)(scg + r_x * 32u + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(scu + r_x * 32u + c0);
            device float4 *dst = (device float4 *)(moe_act + (ulong(tok_a) * (topk + 1u) + sl) * n_ff + n0 + c0);
            dst[0] = (gp[0] / (1.0f + exp(-gp[0]))) * up[0];
            dst[1] = (gp[1] / (1.0f + exp(-gp[1]))) * up[1];
        } else {
            for (uint dc = 0u; dc < 8u; ++dc) {
                if (n0 + c0 + dc < n_ff) {
                    float gv = scg[r_x * 32u + c0 + dc];
                    float uv = scu[r_x * 32u + c0 + dc];
                    moe_act[(ulong(tok_a) * (topk + 1u) + sl) * n_ff + n0 + c0 + dc] = silu_f(gv) * uv;
                }
            }
        }
    }
}

template <typename Loader>
static inline void mcpo_pf_moe_dn_body(
    uint dim, uint n_ff, uint topk, ulong exp_bytes,
    device const uchar *w_dn_exps, device const float *moe_act,
    device const float *top_w, device const uint *b_tok, device const uint *b_slot,
    device const uint4 *work_tiles, device float *slot_out,
    threadgroup float4 *smem_f4, threadgroup uint *tg_tok, threadgroup uint *tg_slot,
    uint2 tgpig, ushort tid, ushort simd)
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 64u;
    uint nb = n_ff >> 5;
    device const uchar *wb = w_dn_exps + ulong(e) * exp_bytes;

    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16u;
    uint row_g = min(n0 + r_w, dim - 1u);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint im_x = r_x >> 3, ly_x = r_x & 7u, ib_b = q_x * 4u + im_x;

    Loader ldr(wb, dim, n_ff, row_g, tid & 1u);

    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    for (uint tm = 0u; tm < tile_n; tm += 32u) {
        uint rx_g = tm + r_x;
        bool tok_ok = (rx_g < tile_n);
        uint tok_a = tok_ok ? tg_tok[rx_g] : 0u;
        uint sl_a = tok_ok ? tg_slot[rx_g] : 0u;

        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint b = 0u; b < nb; ++b) {
            half wv[16];
            ldr.load(b, h_w, wv);
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(moe_act + (ulong(tok_a) * (topk + 1u) + sl_a) * n_ff + b * 32u + q_x * 8u);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
            }
            threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64u + ly_x * 8u);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *lsma = sa + sgc * 4u * 64u;
            threadgroup const half *lsmb = sb + sgr * 2u * 64u;
            #pragma unroll
            for (uint ik = 0u; ik < 4u; ++ik) {
                simdgroup_half8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8u, ulong2(0), false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8u, ulong2(0), false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8u * 64u; lsmb += 4u * 64u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            simdgroup_store(mc[i], sc + (sgr * 16u + (i >> 2) * 8u) * 64u + sgc * 32u + (i & 3u) * 8u, 64u, ulong2(0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            float wgt = top_w[ulong(tok_a) * (topk + 1u) + sl_a];
            uint cb = q_x * 16u;
            if (n0 + cb + 16u <= dim) {
                threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x * 64u + cb);
                device float4 *dst = (device float4 *)(slot_out + (ulong(tok_a) * (topk + 1u) + sl_a) * dim + n0 + cb);
                dst[0] = sp4[0] * wgt; dst[1] = sp4[1] * wgt; dst[2] = sp4[2] * wgt; dst[3] = sp4[3] * wgt;
            } else {
                for (uint dc = 0u; dc < 16u; ++dc) {
                    if (n0 + cb + dc < dim) {
                        slot_out[(ulong(tok_a) * (topk + 1u) + sl_a) * dim + n0 + cb + dc] = sc[r_x * 64u + cb + dc] * wgt;
                    }
                }
            }
        }
    }
}

kernel void mcpo_pf_moe_gu_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *wg [[buffer(1)]],
    device const uchar *wu [[buffer(2)]],
    device const float *cur [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    threadgroup uint tg_tok[64], tg_slot[64];
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    uint n_pad = (n_ff + 31u) & ~31u;
    ulong eb = ulong(n_pad) * (dim >> 1) + ulong(n_pad) * (dim >> 6) * 4u;
    mcpo_pf_moe_gu_body<LoaderQ4A>(n_ff, dim, topk, eb, wg, wu, cur, b_tok, b_slot, work_tiles, moe_act, smem_f4, tg_tok, tg_slot, tgpig, tid, simd);
}

kernel void mcpo_pf_moe_gu_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const uchar *wg [[buffer(1)]],
    device const uchar *wu [[buffer(2)]],
    device const float *cur [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    threadgroup uint tg_tok[64], tg_slot[64];
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    ulong eb = ulong(n_ff) * (dim >> 8) * sizeof(block_q4_K);
    mcpo_pf_moe_gu_body<LoaderQ4K>(n_ff, dim, topk, eb, wg, wu, cur, b_tok, b_slot, work_tiles, moe_act, smem_f4, tg_tok, tg_slot, tgpig, tid, simd);
}

kernel void mcpo_pf_moe_gu_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const uchar *wg [[buffer(1)]],
    device const uchar *wu [[buffer(2)]],
    device const float *cur [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *moe_act [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    threadgroup uint tg_tok[64], tg_slot[64];
    uint n_ff = cfg[0], dim = cfg[1], topk = cfg[2];
    ulong eb = ulong(n_ff) * (dim >> 5) * sizeof(block_q8_0);
    mcpo_pf_moe_gu_body<LoaderQ8>(n_ff, dim, topk, eb, wg, wu, cur, b_tok, b_slot, work_tiles, moe_act, smem_f4, tg_tok, tg_slot, tgpig, tid, simd);
}

kernel void mcpo_pf_moe_dn_q4a(
    constant uint *cfg [[buffer(0)]],
    device const uchar *wd [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    threadgroup uint tg_tok[64], tg_slot[64];
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    uint n_pad = (dim + 31u) & ~31u;
    ulong eb = ulong(n_pad) * (n_ff >> 1) + ulong(n_pad) * (n_ff >> 6) * 4u;
    mcpo_pf_moe_dn_body<LoaderQ4A>(dim, n_ff, topk, eb, wd, moe_act, top_w, b_tok, b_slot, work_tiles, slot_out, smem_f4, tg_tok, tg_slot, tgpig, tid, simd);
}

kernel void mcpo_pf_moe_dn_q6_k(
    constant uint *cfg [[buffer(0)]],
    device const uchar *wd [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    threadgroup uint tg_tok[64], tg_slot[64];
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    ulong eb = ulong(dim) * (n_ff >> 8) * sizeof(block_q6_K);
    mcpo_pf_moe_dn_body<LoaderQ6K>(dim, n_ff, topk, eb, wd, moe_act, top_w, b_tok, b_slot, work_tiles, slot_out, smem_f4, tg_tok, tg_slot, tgpig, tid, simd);
}

kernel void mcpo_pf_moe_dn_q4_k(
    constant uint *cfg [[buffer(0)]],
    device const uchar *wd [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    threadgroup uint tg_tok[64], tg_slot[64];
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    ulong eb = ulong(dim) * (n_ff >> 8) * sizeof(block_q4_K);
    mcpo_pf_moe_dn_body<LoaderQ4K>(dim, n_ff, topk, eb, wd, moe_act, top_w, b_tok, b_slot, work_tiles, slot_out, smem_f4, tg_tok, tg_slot, tgpig, tid, simd);
}

kernel void mcpo_pf_moe_dn_q8_0(
    constant uint *cfg [[buffer(0)]],
    device const uchar *wd [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const uint *b_tok [[buffer(4)]],
    device const uint *b_slot [[buffer(5)]],
    device const uint4 *work_tiles [[buffer(6)]],
    device float *slot_out [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 smem_f4[512];
    threadgroup uint tg_tok[64], tg_slot[64];
    uint dim = cfg[0], n_ff = cfg[1], topk = cfg[2];
    ulong eb = ulong(dim) * (n_ff >> 5) * sizeof(block_q8_0);
    mcpo_pf_moe_dn_body<LoaderQ8>(dim, n_ff, topk, eb, wd, moe_act, top_w, b_tok, b_slot, work_tiles, slot_out, smem_f4, tg_tok, tg_slot, tgpig, tid, simd);
}

kernel void mcpo_swiglu_pair(
    constant uint *cfg [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const float *up [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint n = cfg[0];
    if (tid < n) out[tid] = silu_f(gate[tid]) * up[tid];
}

kernel void mcpo_moe_reduce_add(
    constant uint *cfg [[buffer(0)]],
    device const float *slot_out [[buffer(1)]],
    device const float *shexp_out [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device float *res [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint dim4 = cfg[0] >> 2;
    uint n_tok = cfg[1];
    uint topk = cfg[2];
    uint use_shexp_buf = cfg[3];
    uint d4 = tid.x;
    uint tok = tid.y;
    if (d4 >= dim4 || tok >= n_tok) return;
    device const float4 *so4 = (device const float4 *)slot_out;
    device float4 *r4 = (device float4 *)res;
    ulong base = ulong(tok) * (topk + 1u);
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < topk; ++s) {
        acc += so4[(base + s) * dim4 + d4];
    }
    if (use_shexp_buf) {
        float ws = top_w[ulong(tok) * (topk + 1u) + topk];
        acc += ws * ((device const float4 *)shexp_out)[ulong(tok) * dim4 + d4];
    } else {
        acc += so4[(base + topk) * dim4 + d4];
    }
    r4[ulong(tok) * dim4 + d4] += acc;
}

kernel void mcpo_layernorm_f32(
    constant uint *cfg [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint dim = cfg[0];
    float eps = as_type<float>(cfg[1]);
    device const float4 *x4 = (device const float4 *)(x + ulong(row) * dim);
    device const float4 *w4 = (device const float4 *)w;
    device const float4 *b4 = (device const float4 *)b;
    device float4 *o4 = (device float4 *)(out + ulong(row) * dim);
    uint n4 = dim >> 2;
    threadgroup float pm[4];
    threadgroup float pv[4];

    if (n4 <= 512u) {
        float4 vx[4];
        uint cnt = 0u;
        float sm = 0.0f;
        for (uint i = tid; i < n4; i += 128u) {
            float4 v = x4[i];
            vx[cnt++] = v;
            sm += (v.x + v.y) + (v.z + v.w);
        }
        sm = simd_sum(sm);
        if (lane == 0u) pm[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = ((pm[0] + pm[1]) + (pm[2] + pm[3])) / float(dim);

        float sv = 0.0f;
        for (uint k = 0u; k < cnt; ++k) {
            float4 d = vx[k] - mean;
            vx[k] = d;
            sv += dot(d, d);
        }
        sv = simd_sum(sv);
        if (lane == 0u) pv[sg] = sv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(((pv[0] + pv[1]) + (pv[2] + pv[3])) / float(dim) + eps);

        uint idx = tid;
        for (uint k = 0u; k < cnt; ++k) {
            o4[idx] = vx[k] * inv * w4[idx] + b4[idx];
            idx += 128u;
        }
        return;
    }

    float sm = 0.0f;
    for (uint i = tid; i < n4; i += 128u) {
        float4 v = x4[i];
        sm += (v.x + v.y) + (v.z + v.w);
    }
    sm = simd_sum(sm);
    if (lane == 0u) pm[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = ((pm[0] + pm[1]) + (pm[2] + pm[3])) / float(dim);

    float sv = 0.0f;
    for (uint i = tid; i < n4; i += 128u) {
        float4 d = x4[i] - mean;
        sv += dot(d, d);
    }
    sv = simd_sum(sv);
    if (lane == 0u) pv[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(((pv[0] + pv[1]) + (pv[2] + pv[3])) / float(dim) + eps);

    for (uint i = tid; i < n4; i += 128u) {
        o4[i] = (x4[i] - mean) * inv * w4[i] + b4[i];
    }
}

kernel void mcpo_sdpa_bidir_tc(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const float *k [[buffer(2)]],
    device const float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint seq = cfg[0];
    uint n_heads = cfg[1];
    uint hd = cfg[2];
    uint dim = n_heads * hd;
    uint h = tgpig.x;
    uint q0 = tgpig.y * 32u;
    if (h >= n_heads || q0 >= seq) return;

    uint nt_d = (hd + 7u) >> 3;
    float scale = rsqrt(float(hd));

    threadgroup float4 smem_qkv[640];
    threadgroup half *sq = (threadgroup half *)smem_qkv;
    threadgroup half *skv = sq + 32u * 80u;
    threadgroup float ss[4][8 * 32];
    threadgroup half sp[4][8 * 32];
    threadgroup float row_m[4][8];
    threadgroup float row_l[4][8];
    threadgroup float row_a[4][8];

    bool vec4 = ((hd & 3u) == 0u) && ((dim & 3u) == 0u);
    uint rl = tid >> 2;
    uint q4 = tid & 3u;
    if (vec4) {
        uint gr = q0 + rl;
        #pragma unroll
        for (uint it = 0u; it < 5u; ++it) {
            uint c = (q4 + it * 4u) * 4u;
            *(threadgroup half4 *)(sq + rl * 80u + c) = (gr < seq && c < hd)
                ? half4(*(device const float4 *)(q + ulong(gr) * dim + h * hd + c))
                : half4(0.0h);
        }
    } else {
        for (uint idx = tid; idx < 32u * 80u; idx += 128u) {
            uint r = idx / 80u;
            uint c = idx % 80u;
            uint gr = q0 + r;
            sq[idx] = (gr < seq && c < hd) ? half(q[ulong(gr) * dim + h * hd + c]) : 0.0h;
        }
    }
    if (lane < 8u) {
        row_m[sg][lane] = -1e30f;
        row_l[sg][lane] = 0.0f;
        row_a[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 mo[10];
    #pragma unroll
    for (uint d = 0u; d < 10u; ++d) mo[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 < seq; t0 += 32u) {
        uint tn = min(32u, seq - t0);
        if (vec4) {
            #pragma unroll
            for (uint it = 0u; it < 5u; ++it) {
                uint c = (q4 + it * 4u) * 4u;
                *(threadgroup half4 *)(skv + rl * 80u + c) = (rl < tn && c < hd)
                    ? half4(*(device const float4 *)(k + ulong(t0 + rl) * dim + h * hd + c))
                    : half4(0.0h);
            }
        } else {
            for (uint idx = tid; idx < 32u * 80u; idx += 128u) {
                uint r = idx / 80u;
                uint c = idx % 80u;
                skv[idx] = (r < tn && c < hd) ? half(k[ulong(t0 + r) * dim + h * hd + c]) : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < nt_d; ++d) {
            uint dd = d * 8u;
            simdgroup_half8x8 qa, kb0, kb1, kb2, kb3;
            simdgroup_load(qa, &sq[(sg * 8u) * 80u + dd], 80u);
            simdgroup_load(kb0, &skv[0u * 80u + dd], 80u, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8u * 80u + dd], 80u, ulong2(0, 0), true);
            simdgroup_load(kb2, &skv[16u * 80u + dd], 80u, ulong2(0, 0), true);
            simdgroup_load(kb3, &skv[24u * 80u + dd], 80u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms0, qa, kb0, ms0);
            simdgroup_multiply_accumulate(ms1, qa, kb1, ms1);
            simdgroup_multiply_accumulate(ms2, qa, kb2, ms2);
            simdgroup_multiply_accumulate(ms3, qa, kb3, ms3);
        }
        simdgroup_store(ms0, &ss[sg][0u], 32u);
        simdgroup_store(ms1, &ss[sg][8u], 32u);
        simdgroup_store(ms2, &ss[sg][16u], 32u);
        simdgroup_store(ms3, &ss[sg][24u], 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            float sv = (lane < tn) ? (ss[sg][r * 32u + lane] * scale) : -1e30f;
            float rm = simd_max(sv);
            float old_m = row_m[sg][r];
            float old_l = row_l[sg][r];
            float new_m = max(old_m, rm);
            float alpha = (old_l > 0.0f) ? exp(old_m - new_m) : 0.0f;
            float pv = (lane < tn) ? exp(sv - new_m) : 0.0f;
            float ls = simd_sum(pv);
            sp[sg][r * 32u + lane] = half(pv);
            if (lane == 0u) {
                row_m[sg][r] = new_m;
                row_l[sg][r] = old_l * alpha + ls;
                row_a[sg][r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 > 0u) {
            float a = row_a[sg][mma_fm(lane)];
            for (uint d = 0u; d < nt_d; ++d) {
                mo[d].thread_elements()[0] *= a;
                mo[d].thread_elements()[1] *= a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (vec4) {
            #pragma unroll
            for (uint it = 0u; it < 5u; ++it) {
                uint c = (q4 + it * 4u) * 4u;
                *(threadgroup half4 *)(skv + rl * 80u + c) = (rl < tn && c < hd)
                    ? half4(*(device const float4 *)(v + ulong(t0 + rl) * dim + h * hd + c))
                    : half4(0.0h);
            }
        } else {
            for (uint idx = tid; idx < 32u * 80u; idx += 128u) {
                uint r = idx / 80u;
                uint c = idx % 80u;
                skv[idx] = (r < tn && c < hd) ? half(v[ulong(t0 + r) * dim + h * hd + c]) : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 4u; ++kk) {
            simdgroup_half8x8 pa;
            simdgroup_load(pa, &sp[sg][kk * 8u], 32u);
            for (uint d = 0u; d < nt_d; ++d) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &skv[(kk * 8u) * 80u + d * 8u], 80u);
                simdgroup_multiply_accumulate(mo[d], pa, vb, mo[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / row_l[sg][mma_fm(lane)];
    for (uint d = 0u; d < nt_d; ++d) {
        mo[d].thread_elements()[0] *= inv_l;
        mo[d].thread_elements()[1] *= inv_l;
    }

    threadgroup float *sout = (threadgroup float *)sq;
    for (uint d = 0u; d < nt_d; ++d) {
        simdgroup_store(mo[d], sout + (sg * 8u) * 80u + d * 8u, 80u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vec4) {
        uint gr = q0 + rl;
        if (gr < seq) {
            #pragma unroll
            for (uint it = 0u; it < 5u; ++it) {
                uint c = (q4 + it * 4u) * 4u;
                if (c < hd) {
                    *(device float4 *)(out + ulong(gr) * dim + h * hd + c) = *(threadgroup const float4 *)(sout + rl * 80u + c);
                }
            }
        }
    } else {
        for (uint idx = tid; idx < 32u * 80u; idx += 128u) {
            uint r = idx / 80u;
            uint c = idx % 80u;
            uint gr = q0 + r;
            if (gr < seq && c < hd) {
                out[ulong(gr) * dim + h * hd + c] = sout[idx];
            }
        }
    }
}

kernel void mcpo_sdpa_bidir(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const float *k [[buffer(2)]],
    device const float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint seq = cfg[0];
    uint n_heads = cfg[1];
    uint hd = cfg[2];
    uint dim = n_heads * hd;
    uint h = tgpig.x;
    uint iq = tgpig.y;
    if (h >= n_heads || iq >= seq) return;

    float scale = rsqrt(float(hd));
    device const float *qh = q + ulong(iq) * dim + h * hd;
    float qv[4], acc[4];
    uint epl = (hd + 31u) >> 5;
    for (uint e = 0u; e < epl; ++e) {
        uint idx = lane + e * 32u;
        qv[e] = (idx < hd) ? qh[idx] : 0.0f;
        acc[e] = 0.0f;
    }

    float m = -1e30f, l = 0.0f;
    for (uint j = sg; j < seq; j += 4u) {
        device const float *kh = k + ulong(j) * dim + h * hd;
        device const float *vh = v + ulong(j) * dim + h * hd;
        float d = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            uint idx = lane + e * 32u;
            if (idx < hd) d += qv[e] * kh[idx];
        }
        float s = simd_sum(d) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        for (uint e = 0u; e < epl; ++e) {
            uint idx = lane + e * 32u;
            if (idx < hd) acc[e] = acc[e] * alpha + p * vh[idx];
        }
        m = m_new;
    }

    threadgroup float tm[4], tl[4];
    threadgroup float ta[4][4][32];
    if (lane == 0u) { tm[sg] = m; tl[sg] = l; }
    for (uint e = 0u; e < epl; ++e) ta[sg][e][lane] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float ltot = 0.0f;
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint s = 0u; s < 4u; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            for (uint e = 0u; e < epl; ++e) ov[e] += ta[s][e][lane] * w;
        }
        float inv_l = ltot > 0.0f ? (1.0f / ltot) : 0.0f;
        device float *oh = out + ulong(iq) * dim + h * hd;
        for (uint e = 0u; e < epl; ++e) {
            uint idx = lane + e * 32u;
            if (idx < hd) oh[idx] = ov[e] * inv_l;
        }
    }
}

kernel void mcpo_vision_win2x2_attn(
    constant uint *cfg [[buffer(0)]],
    device const float *q [[buffer(1)]],
    device const float *k [[buffer(2)]],
    device const float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint cur_h = cfg[0], cur_w = cfg[1], n_heads = cfg[2], hd = cfg[3];
    uint dim = n_heads * hd;
    uint mh = cur_h >> 1, mw = cur_w >> 1;
    uint win_id = tgpig.x, h = tgpig.y, u = tgpig.z;
    if (win_id >= mh * mw || h >= n_heads || u >= 4u) return;

    uint wy = win_id / mw, wx = win_id % mw;
    uint idxs[4] = {
        (wy * 2u + 0u) * cur_w + (wx * 2u + 0u),
        (wy * 2u + 0u) * cur_w + (wx * 2u + 1u),
        (wy * 2u + 1u) * cur_w + (wx * 2u + 0u),
        (wy * 2u + 1u) * cur_w + (wx * 2u + 1u)
    };
    float scale = rsqrt(float(hd));
    uint epl = (hd + 31u) >> 5;
    device const float *qh = q + ulong(idxs[u]) * dim + h * hd;
    float qv[4];
    for (uint e = 0u; e < epl; ++e) {
        uint idx = lane + e * 32u;
        qv[e] = (idx < hd) ? qh[idx] : 0.0f;
    }

    float sc[4];
    float mx = -1e30f;
    for (uint j = 0u; j < 4u; ++j) {
        device const float *kh = k + ulong(idxs[j]) * dim + h * hd;
        float d = 0.0f;
        for (uint e = 0u; e < epl; ++e) {
            uint idx = lane + e * 32u;
            if (idx < hd) d += qv[e] * kh[idx];
        }
        sc[j] = simd_sum(d) * scale;
        mx = max(mx, sc[j]);
    }
    float l = 0.0f;
    for (uint j = 0u; j < 4u; ++j) { sc[j] = exp(sc[j] - mx); l += sc[j]; }
    float inv_l = 1.0f / l;
    device float *oh = out + ulong(idxs[u]) * dim + h * hd;
    for (uint e = 0u; e < epl; ++e) {
        uint idx = lane + e * 32u;
        if (idx < hd) {
            float acc = 0.0f;
            for (uint j = 0u; j < 4u; ++j) acc += (sc[j] * inv_l) * v[ulong(idxs[j]) * dim + h * hd + idx];
            oh[idx] = acc;
        }
    }
}

kernel void mcpo_vision_merge2x2(
    constant uint *cfg [[buffer(0)]],
    device const float *in [[buffer(1)]],
    device float *merged [[buffer(2)]],
    device float *mean_res [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint cur_h = cfg[0], cur_w = cfg[1], dim = cfg[2], write_mean = cfg[3];
    uint mh = cur_h >> 1, mw = cur_w >> 1;
    uint d = tid.x, m_idx = tid.y;
    if (d >= dim || m_idx >= mh * mw) return;

    uint wy = m_idx / mw, wx = m_idx % mw;
    uint i0 = (wy * 2u + 0u) * cur_w + (wx * 2u + 0u);
    uint i1 = (wy * 2u + 0u) * cur_w + (wx * 2u + 1u);
    uint i2 = (wy * 2u + 1u) * cur_w + (wx * 2u + 0u);
    uint i3 = (wy * 2u + 1u) * cur_w + (wx * 2u + 1u);
    float v0 = in[ulong(i0) * dim + d];
    float v1 = in[ulong(i1) * dim + d];
    float v2 = in[ulong(i2) * dim + d];
    float v3 = in[ulong(i3) * dim + d];
    ulong mo = ulong(m_idx) * (4u * dim);
    merged[mo + 0u * dim + d] = v0;
    merged[mo + 1u * dim + d] = v1;
    merged[mo + 2u * dim + d] = v2;
    merged[mo + 3u * dim + d] = v3;
    if (write_mean) mean_res[ulong(m_idx) * dim + d] = 0.25f * ((v0 + v1) + (v2 + v3));
}

kernel void mcpo_vision_add_pos(
    constant uint *cfg [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device const half *pos_emb [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint h_p = cfg[0], w_p = cfg[1], dim = cfg[2], pside = cfg[3];
    uint d = tid.x, p = tid.y;
    if (d >= dim || p >= h_p * w_p) return;
    uint py = p / w_p, px = p % w_p;
    uint by = min(uint(floor((float(py) / float(h_p)) * float(pside))), pside - 1u);
    uint bx = min(uint(floor((float(px) / float(w_p)) * float(pside))), pside - 1u);
    hidden[ulong(p) * dim + d] += float(pos_emb[ulong(by * pside + bx) * dim + d]);
}

kernel void mcpo_audio_im2col(
    constant uint *cfg [[buffer(0)]],
    device const float *in_buf [[buffer(1)]],
    device float *col_out [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint c_in = cfg[0];
    uint t_in = cfg[1];
    uint stride = cfg[2];
    uint in_ct = cfg[3];
    uint t_out = (t_in + 2u - 3u) / stride + 1u;
    uint ic = tid.x;
    uint t = tid.y;
    if (ic >= c_in || t >= t_out) return;

    int t0 = int(t * stride) - 1;
    device float *dst = col_out + ulong(t) * (c_in * 3u) + ic * 3u;
    for (int k = 0; k < 3; ++k) {
        int ti = t0 + k;
        float v = 0.0f;
        if (ti >= 0 && ti < int(t_in)) {
            v = in_ct ? in_buf[ulong(ic) * t_in + uint(ti)] : in_buf[ulong(uint(ti)) * c_in + ic];
        }
        dst[k] = v;
    }
}

kernel void mcpo_audio_add_pos(
    constant uint *cfg [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    device const float *pos_emb [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint t_len = cfg[0], dim = cfg[1], max_pos = cfg[2];
    uint d = tid.x, t = tid.y;
    if (d >= dim || t >= t_len) return;
    uint pi = min(t, max_pos - 1u);
    hidden[ulong(t) * dim + d] += pos_emb[ulong(pi) * dim + d];
}

kernel void mcpo_audio_avgpool(
    constant uint *cfg [[buffer(0)]],
    device const float *in [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint t_in = cfg[0], dim = cfg[1], step = cfg[2];
    uint t_out = max(1u, t_in / step);
    uint d = tid.x, o = tid.y;
    if (d >= dim || o >= t_out) return;
    uint ts = o * step;
    uint te = min(ts + step, t_in);
    float acc = 0.0f;
    for (uint t = ts; t < te; ++t) acc += in[ulong(t) * dim + d];
    out[ulong(o) * dim + d] = acc / float(te - ts);
}
