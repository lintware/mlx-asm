#include <metal_stdlib>
using namespace metal;

constant bool FC_ALIGNED_W [[function_constant(0)]];
constant bool FC_ALIGNED_BF16_S [[function_constant(1)]];
constant bool FC_KV_INT8 [[function_constant(2)]];

/* ============================================================================
 * Shared Parameter Structs (keep aligned with glimmer_metal.m)
 * ============================================================================ */

struct glimmer_affine_params_t {
    uint N;
    uint K;
    uint T;
    uint group_size;
    uint bits;        /* 4 or 8 */
    uint scale_dtype; /* 0 = BF16, 1 = F16, 2 = F32 */
    uint add_res;     /* 0 = overwrite, 1 = accumulate onto out */
    uint w_shift;     /* (wOff & 3) * 8 in {0, 8, 16, 24} */
    uint K_stride;    /* 0 = K, else full weight row K stride */
    uint pad[3];
};

struct glimmer_af4_i8_params_t {
    uint N_slice;
    uint K_slice;
    uint K_full;
    uint row_off;
    uint col_off;
    uint scale_dtype;
    uint w_shift;
    uint pad;
};

struct glimmer_fused_swiglu_params_t {
    uint N;
    uint K;
    uint T;
    uint group_size;
    uint scale_dtype;
    uint w_shift_g;
    uint w_shift_u;
    uint pad;
};

struct glimmer_dense_params_t {
    uint N;
    uint K;
    uint T;
    uint dtype;   /* 0 = BF16, 1 = F16, 2 = F32 */
    uint add_res;
    uint pad[3];
};

struct glimmer_fq4_params_t {
    uint N;
    uint K;
    uint T;
    uint group_size;
    uint add_res;
    uint w_shift;
    uint pad[2];
};

struct glimmer_embed_params_t {
    uint T;
    uint vocab;
    uint hidden;
    uint group_size;
    uint bits;        /* 0 = dense, 4 = affine4, 8 = affine8 */
    uint scale_dtype; /* 0 = BF16, 1 = F16, 2 = F32 */
    uint w_shift;
    uint pad;
};

struct glimmer_norm_params_t {
    uint T;
    uint hidden;
    uint mode;     /* 0 = unweighted, 1 = w, 2 = 1.0 + w */
    uint w_dtype;  /* 0 = BF16, 1 = F16, 2 = F32 */
    uint add_res;  /* 0 = out = norm(x), 1 = out += norm(x) */
    float eps;
    uint pad[2];
};

struct glimmer_qk_norm_params_t {
    uint T;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float eps;
    float qk_scale;
    uint has_weights; /* 0 = unweighted + qk_scale on Q / 1.0 on K; 1 = BF16 q_norm/k_norm */
    uint pad;
};

struct glimmer_rope_params_t {
    uint T;
    uint n_heads;
    uint head_dim;
    uint start_pos;
    float rope_theta;
    uint pad[3];
};

struct glimmer_kv_store_params_t {
    uint T;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_ctx;
    uint layer_idx;
    uint n_layers;
    uint pad;
};

struct glimmer_attn_params_t {
    uint T;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint sliding_window; /* 0 = full causal */
    uint kv_is_bf16;     /* 0 = float* [pos, kv_heads, head_dim], 1 = bfloat* [pos, 2, kv_heads, head_dim] */
    uint has_gate;       /* 0 = no gate, 1 = sigmoid(gate) */
};

struct glimmer_softcap_params_t {
    uint n;
    float output_multiplier;
    float softcap;
    uint pad;
};

struct glimmer_draft_conv_params_t {
    uint rows;
    uint hidden;
    uint conv_group_size;
    uint finish; /* 0 = prepare, 1 = residual */
    uint w_dtype; /* 0 = BF16, 2 = F32 */
    uint pad[3];
};

struct glimmer_draft_attn_params_t {
    uint rows;
    uint ctx_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint is_causal;
    uint layer_idx;
    uint n_layers;
    uint pad[3];
};

struct glimmer_topk_params_t {
    uint rows;
    uint vocab;
    uint pad[2];
};

struct glimmer_selector_params_t {
    uint rows; /* n_draft proposal rows */
    uint vocab;
    uint rank;
    int anchor;
};

struct glimmer_capture_params_t {
    uint T;
    uint hidden;
    uint n_target_layers;
    uint slot;
};

struct glimmer_norm_add_norm_params_t {
    uint T;
    uint hidden;
    uint mode1;
    uint w1_dtype;
    uint mode2;
    uint w2_dtype;
    uint has_norm2;
    int  capture_slot;
    uint n_target_layers;
    float eps1;
    float eps2;
    uint pad;
};

struct glimmer_qknrk_params_t {
    uint T;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint max_ctx;
    float eps;
    float qk_scale;
    float rope_theta;
    uint pad[3];
};

struct glimmer_attn_sk_params_t {
    uint T;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint sliding_window;
    uint n_splits;
    uint part_stride;
};

struct glimmer_argmax_s_params_t {
    uint vocab;
    uint n_blk;
    uint pad[2];
};

struct glimmer_qkvg_params_t {
    uint K;
    uint q_dim;
    uint kv_dim;
    uint T;
    uint scale_dtype;
    uint w_sh_q;
    uint w_sh_k;
    uint w_sh_v;
    uint w_sh_g;
    uint pad[3];
};

struct glimmer_prep_verify_params_t {
    int anchor;
    uint n_draft;
    uint pad[2];
};

struct glimmer_draft_qknrk_params_t {
    uint rows;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_ctx;
    uint layer_idx;
    uint n_layers;
    uint w_dtype;
    uint store_kv;
    float eps;
    float rope_theta;
};

/* ============================================================================
 * Scalar Converters
 * ============================================================================ */

inline ushort ld_u16_unaligned(device const uchar *p)
{
    packed_uchar2 b = *(device const packed_uchar2 *)p;
    return ushort(b[0]) | (ushort(b[1]) << 8u);
}

inline uint ld_u32_unaligned(device const uchar *p)
{
    packed_uchar4 b = *(device const packed_uchar4 *)p;
    return uint(b[0]) | (uint(b[1]) << 8u) | (uint(b[2]) << 16u) | (uint(b[3]) << 24u);
}

inline float read_scalar(device const uchar *buf, ulong idx, uint dtype)
{
    if (dtype == 0u) {
        ushort u = ld_u16_unaligned(buf + (idx << 1));
        return as_type<float>(uint(u) << 16u);
    } else if (dtype == 1u) {
        ushort u = ld_u16_unaligned(buf + (idx << 1));
        return float(as_type<half>(u));
    } else {
        return as_type<float>(ld_u32_unaligned(buf + (idx << 2)));
    }
}

inline half read_scalar_h(device const uchar *buf, ulong idx, uint dtype)
{
    if (dtype == 0u) {
        ushort u = ld_u16_unaligned(buf + (idx << 1));
        return half(as_type<float>(uint(u) << 16u));
    } else if (dtype == 1u) {
        return as_type<half>(ld_u16_unaligned(buf + (idx << 1)));
    } else {
        return half(as_type<float>(ld_u32_unaligned(buf + (idx << 2))));
    }
}

inline uint4 gl_extract_u32x4(uint4 a, uint4 b, uint b_off)
{
    uint ww = b_off >> 2u;
    uint sh = (b_off & 3u) << 3u;
    uint4 lo, hi;
    if (ww == 0u)      { lo = a; hi = uint4(a.y, a.z, a.w, b.x); }
    else if (ww == 1u) { lo = uint4(a.y, a.z, a.w, b.x); hi = uint4(a.z, a.w, b.x, b.y); }
    else if (ww == 2u) { lo = uint4(a.z, a.w, b.x, b.y); hi = uint4(a.w, b.x, b.y, b.z); }
    else               { lo = uint4(a.w, b.x, b.y, b.z); hi = b; }
    if (sh == 0u) return lo;
    uint rsh = 32u - sh;
    return (lo >> sh) | (hi << rsh);
}

inline float gl_q4_dot32_f(uint4 q,
                           float4 x0, float4 x1, float4 x2, float4 x3,
                           float4 x4, float4 x5, float4 x6, float4 x7)
{
    float4 a = float4(ushort4(q.x & 15u, (q.x >> 4) & 15u, (q.x >> 8) & 15u, (q.x >> 12) & 15u)) * x0;
    a = fma(float4(ushort4((q.x >> 16) & 15u, (q.x >> 20) & 15u, (q.x >> 24) & 15u, q.x >> 28)), x1, a);
    a = fma(float4(ushort4(q.y & 15u, (q.y >> 4) & 15u, (q.y >> 8) & 15u, (q.y >> 12) & 15u)), x2, a);
    a = fma(float4(ushort4((q.y >> 16) & 15u, (q.y >> 20) & 15u, (q.y >> 24) & 15u, q.y >> 28)), x3, a);
    a = fma(float4(ushort4(q.z & 15u, (q.z >> 4) & 15u, (q.z >> 8) & 15u, (q.z >> 12) & 15u)), x4, a);
    a = fma(float4(ushort4((q.z >> 16) & 15u, (q.z >> 20) & 15u, (q.z >> 24) & 15u, q.z >> 28)), x5, a);
    a = fma(float4(ushort4(q.w & 15u, (q.w >> 4) & 15u, (q.w >> 8) & 15u, (q.w >> 12) & 15u)), x6, a);
    a = fma(float4(ushort4((q.w >> 16) & 15u, (q.w >> 20) & 15u, (q.w >> 24) & 15u, q.w >> 28)), x7, a);
    return (a.x + a.y) + (a.z + a.w);
}

inline uint gl_ld_u32(device const uint *W, ulong idx, uint w_shift)
{
    if (w_shift == 0u) return W[idx];
    return (W[idx] >> w_shift) | (W[idx + 1u] << (32u - w_shift));
}

inline uint2 gl_ld_u32x2(device const uint *W, ulong idx, uint w_shift)
{
    if (w_shift == 0u) return uint2(W[idx], W[idx + 1u]);
    uint rsh = 32u - w_shift;
    uint u0 = W[idx], u1 = W[idx + 1u], u2 = W[idx + 2u];
    return uint2((u0 >> w_shift) | (u1 << rsh), (u1 >> w_shift) | (u2 << rsh));
}

inline ushort gl_mma_fm(ushort l)
{
    return ((l >> 2) & 4) + ((l >> 1) & 3);
}

inline ushort gl_mma_fn(ushort l)
{
    return ((l >> 2) & 2) * 2 + (l & 1) * 2;
}

inline void gl_affine4_nosmem_mma8(
    uint2 qu, half d, half b, thread const simdgroup_half8x8 Xm[8], thread simdgroup_float8x8 &mc)
{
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

inline void gl_load_xm_k64(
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

/* ============================================================================
 * MLX Affine 4-bit & 8-bit Matvec / Matmul
 * ============================================================================ */

kernel void glimmer_affine4_matvec_g64_u4_f32(
    device float *y [[buffer(0)]],
    device const uint4 *W16 [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float4 *X4 [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= p.N) return;

    uint ng = p.K >> 6u;
    uint q_cols = p.K >> 5u;
    uint b_idx = lane >> 1u;
    uint hi = lane & 1u;
    uint even_lane = lane & ~1u;
    uint b_off = p.w_shift;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);
    ulong wb0 = ulong(r0) * q_cols, wb1 = ulong(r1) * q_cols;
    ulong gb0 = ulong(r0) * ng, gb1 = ulong(r1) * ng;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b0 = 0u; b0 < ng; b0 += 16u) {
        uint b = b0 + b_idx;
        bool active = (b < ng);
        uint col_q = (b0 << 1u) + lane;
        uint q_clamped = min(col_q, q_cols - 1u);
        bool need_next_mem = (lane == 31u || (col_q + 1u == q_cols));

        uint4 w0 = W16[wb0 + q_clamped];
        uint4 w1 = W16[wb1 + q_clamped];
        if (b_off != 0u) {
            uint4 n0 = simd_shuffle_down(w0, 1u);
            uint4 n1 = simd_shuffle_down(w1, 1u);
            if (need_next_mem) {
                n0 = W16[wb0 + q_clamped + 1u];
                n1 = W16[wb1 + q_clamped + 1u];
            }
            w0 = gl_extract_u32x4(w0, n0, b_off);
            w1 = gl_extract_u32x4(w1, n1, b_off);
        }

        float s0 = (active && hi == 0u) ? read_scalar(scales, gb0 + b, p.scale_dtype) : 0.0f;
        float m0 = (active && hi == 0u) ? read_scalar(biases, gb0 + b, p.scale_dtype) : 0.0f;
        float s1 = (active && hi == 0u) ? read_scalar(scales, gb1 + b, p.scale_dtype) : 0.0f;
        float m1 = (active && hi == 0u) ? read_scalar(biases, gb1 + b, p.scale_dtype) : 0.0f;
        s0 = simd_shuffle(s0, even_lane); m0 = simd_shuffle(m0, even_lane);
        s1 = simd_shuffle(s1, even_lane); m1 = simd_shuffle(m1, even_lane);

        if (active) {
            uint xo = col_q << 3u;
            float4 d0 = float4(0.0f), d1 = float4(0.0f), xs = float4(0.0f);
            { float4 x0 = X4[xo + 0u], x1 = X4[xo + 1u]; xs += x0 + x1;
              d0 = fma(float4(ushort4(w0.x&15u,(w0.x>>4)&15u,(w0.x>>8)&15u,(w0.x>>12)&15u)), x0, d0);
              d0 = fma(float4(ushort4((w0.x>>16)&15u,(w0.x>>20)&15u,(w0.x>>24)&15u,w0.x>>28)), x1, d0);
              d1 = fma(float4(ushort4(w1.x&15u,(w1.x>>4)&15u,(w1.x>>8)&15u,(w1.x>>12)&15u)), x0, d1);
              d1 = fma(float4(ushort4((w1.x>>16)&15u,(w1.x>>20)&15u,(w1.x>>24)&15u,w1.x>>28)), x1, d1); }
            { float4 x0 = X4[xo + 2u], x1 = X4[xo + 3u]; xs += x0 + x1;
              d0 = fma(float4(ushort4(w0.y&15u,(w0.y>>4)&15u,(w0.y>>8)&15u,(w0.y>>12)&15u)), x0, d0);
              d0 = fma(float4(ushort4((w0.y>>16)&15u,(w0.y>>20)&15u,(w0.y>>24)&15u,w0.y>>28)), x1, d0);
              d1 = fma(float4(ushort4(w1.y&15u,(w1.y>>4)&15u,(w1.y>>8)&15u,(w1.y>>12)&15u)), x0, d1);
              d1 = fma(float4(ushort4((w1.y>>16)&15u,(w1.y>>20)&15u,(w1.y>>24)&15u,w1.y>>28)), x1, d1); }
            { float4 x0 = X4[xo + 4u], x1 = X4[xo + 5u]; xs += x0 + x1;
              d0 = fma(float4(ushort4(w0.z&15u,(w0.z>>4)&15u,(w0.z>>8)&15u,(w0.z>>12)&15u)), x0, d0);
              d0 = fma(float4(ushort4((w0.z>>16)&15u,(w0.z>>20)&15u,(w0.z>>24)&15u,w0.z>>28)), x1, d0);
              d1 = fma(float4(ushort4(w1.z&15u,(w1.z>>4)&15u,(w1.z>>8)&15u,(w1.z>>12)&15u)), x0, d1);
              d1 = fma(float4(ushort4((w1.z>>16)&15u,(w1.z>>20)&15u,(w1.z>>24)&15u,w1.z>>28)), x1, d1); }
            { float4 x0 = X4[xo + 6u], x1 = X4[xo + 7u]; xs += x0 + x1;
              d0 = fma(float4(ushort4(w0.w&15u,(w0.w>>4)&15u,(w0.w>>8)&15u,(w0.w>>12)&15u)), x0, d0);
              d0 = fma(float4(ushort4((w0.w>>16)&15u,(w0.w>>20)&15u,(w0.w>>24)&15u,w0.w>>28)), x1, d0);
              d1 = fma(float4(ushort4(w1.w&15u,(w1.w>>4)&15u,(w1.w>>8)&15u,(w1.w>>12)&15u)), x0, d1);
              d1 = fma(float4(ushort4((w1.w>>16)&15u,(w1.w>>20)&15u,(w1.w>>24)&15u,w1.w>>28)), x1, d1); }
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            a0 += ((d0.x + d0.y) + (d0.z + d0.w)) * s0 + sx * m0;
            a1 += ((d1.x + d1.y) + (d1.z + d1.w)) * s1 + sx * m1;
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.add_res) {
            y[row0] += a0;
            if (row0 + 1u < p.N) y[row0 + 1u] += a1;
        } else {
            y[row0] = a0;
            if (row0 + 1u < p.N) y[row0 + 1u] = a1;
        }
    }
}

kernel void glimmer_affine4_matvec_g64_4r_f32(
    device float *y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *x [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tg_id * 4u + sg) * 4u;
    if (row0 >= p.N) return;

    uint packed_cols = p.K >> 3;
    uint ng = p.K >> 6;
    uint b_idx = lane >> 3;
    uint p_lane = lane & 7u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = b_idx; b < ng; b += 4u) {
        uint col0 = (b << 6) + (p_lane << 3);
        device const float *xp = x + col0;
        float4 x0 = *(device const float4 *)(xp);
        float4 x1 = *(device const float4 *)(xp + 4u);
        float sx = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
        uint w_col = (b << 3) + p_lane;
        #pragma unroll
        for (uint r = 0u; r < 4u; r++) {
            uint rr = min(row0 + r, p.N - 1u);
            ulong g = ulong(rr) * ng + b;
            float s = read_scalar(scales, g, p.scale_dtype);
            float bias = read_scalar(biases, g, p.scale_dtype);
            uint pk = gl_ld_u32(W, ulong(rr) * packed_cols + w_col, p.w_shift);
            float4 q0 = float4(float(pk & 0xFu),
                               float((pk >> 4) & 0xFu),
                               float((pk >> 8) & 0xFu),
                               float((pk >> 12) & 0xFu));
            float4 q1 = float4(float((pk >> 16) & 0xFu),
                               float((pk >> 20) & 0xFu),
                               float((pk >> 24) & 0xFu),
                               float((pk >> 28) & 0xFu));
            float v = (dot(q0, x0) + dot(q1, x1)) * s + sx * bias;
            if (r == 0u) a0 += v;
            else if (r == 1u) a1 += v;
            else if (r == 2u) a2 += v;
            else a3 += v;
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0u) {
        if (p.add_res) {
            y[row0] += a0;
            if (row0 + 1u < p.N) y[row0 + 1u] += a1;
            if (row0 + 2u < p.N) y[row0 + 2u] += a2;
            if (row0 + 3u < p.N) y[row0 + 3u] += a3;
        } else {
            y[row0] = a0;
            if (row0 + 1u < p.N) y[row0 + 1u] = a1;
            if (row0 + 2u < p.N) y[row0 + 2u] = a2;
            if (row0 + 3u < p.N) y[row0 + 3u] = a3;
        }
    }
}

inline uint2 gl_ld_u32x2_fc(device const uint *W, ulong idx, uint w_shift)
{
    if (FC_ALIGNED_W) return uint2(W[idx], W[idx + 1u]);
    return gl_ld_u32x2(W, idx, w_shift);
}

inline half gl_read_scalar_h_fc(device const uchar *buf, ulong idx, uint dtype)
{
    if (FC_ALIGNED_BF16_S) {
        ushort u = ((device const ushort *)buf)[idx];
        return half(as_type<float>(uint(u) << 16u));
    }
    return read_scalar_h(buf, idx, dtype);
}

kernel void glimmer_affine4_regmma_g64_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint packed_cols = K >> 3u;
    uint t0 = tgpig.y * 8u;
    if (t0 >= T) return;

    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * ng;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[8 * 512];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 8u) {
        if (t0 + tok < T) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                uint kcol = g0 * 64u + r * 256u + f4 * 16u;
                if (kcol < K) {
                    device const float4 *xp = (device const float4 *)(X + ulong(t0 + tok) * K + kcol);
                    threadgroup half4 *sp = (threadgroup half4 *)(sX + tok * 512u + r * 256u + f4 * 16u);
                    sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 8u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint2 qu = gl_ld_u32x2_fc(W, wb + woff, p.w_shift);
            half d = gl_read_scalar_h_fc(scales, gb + g, p.scale_dtype);
            half b = gl_read_scalar_h_fc(biases, gb + g, p.scale_dtype);
            uint ko = (g - g0) * 64u + x_off_local;
            threadgroup const half *pa = sX + ulong(fc) * 512u + ko;
            threadgroup const half *pb = sX + ulong(fc + 1u) * 512u + ko;
            half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
            half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
            simdgroup_half8x8 Xm[8];
            Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
            Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
            Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
            Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
            Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
            Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
            Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
            Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
            gl_affine4_nosmem_mma8(qu, d, b, Xm, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ta = t0 + fc, tb = ta + 1u;
    if (row < N) {
        if (p.add_res) {
            if (ta < T) Y[ulong(ta) * N + row] += mc.thread_elements()[0];
            if (tb < T) Y[ulong(tb) * N + row] += mc.thread_elements()[1];
        } else {
            if (ta < T) Y[ulong(ta) * N + row] = mc.thread_elements()[0];
            if (tb < T) Y[ulong(tb) * N + row] = mc.thread_elements()[1];
        }
    }
}

kernel void glimmer_affine4_regmma_g64_swiglu_f32(
    device float *Y [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *Sg [[buffer(2)]],
    device const uchar *Bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *Su [[buffer(5)]],
    device const uchar *Bu [[buffer(6)]],
    device const float *X [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint packed_cols = K >> 3u;
    uint t0 = tgpig.y * 8u;
    if (t0 >= T) return;

    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * ng;

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[8 * 512];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 8u) {
        if (t0 + tok < T) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                uint kcol = g0 * 64u + r * 256u + f4 * 16u;
                if (kcol < K) {
                    device const float4 *xp = (device const float4 *)(X + ulong(t0 + tok) * K + kcol);
                    threadgroup half4 *sp = (threadgroup half4 *)(sX + tok * 512u + r * 256u + f4 * 16u);
                    sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 8u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint2 qg = gl_ld_u32x2_fc(Wg, wb + woff, p.w_shift_g);
            uint2 qu = gl_ld_u32x2_fc(Wu, wb + woff, p.w_shift_u);
            half dg = gl_read_scalar_h_fc(Sg, gb + g, p.scale_dtype);
            half bg = gl_read_scalar_h_fc(Bg, gb + g, p.scale_dtype);
            half du = gl_read_scalar_h_fc(Su, gb + g, p.scale_dtype);
            half bu = gl_read_scalar_h_fc(Bu, gb + g, p.scale_dtype);
            uint ko = (g - g0) * 64u + x_off_local;
            threadgroup const half *pa = sX + ulong(fc) * 512u + ko;
            threadgroup const half *pb = sX + ulong(fc + 1u) * 512u + ko;
            half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
            half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
            simdgroup_half8x8 Xm[8];
            Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
            Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
            Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
            Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
            Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
            Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
            Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
            Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
            gl_affine4_nosmem_mma8(qg, dg, bg, Xm, mcg);
            gl_affine4_nosmem_mma8(qu, du, bu, Xm, mcu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ta = t0 + fc, tb = ta + 1u;
    if (row < N) {
        float g0 = mcg.thread_elements()[0], u0 = mcu.thread_elements()[0];
        float g1 = mcg.thread_elements()[1], u1 = mcu.thread_elements()[1];
        if (ta < T) Y[ulong(ta) * N + row] = (g0 / (1.0f + exp(-g0))) * u0;
        if (tb < T) Y[ulong(tb) * N + row] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

kernel void glimmer_affine4_regmma_g64_pair_f32(
    device float *Ya [[buffer(0)]],
    device float *Yb [[buffer(1)]],
    device const uint *Wa [[buffer(2)]],
    device const uchar *Sa [[buffer(3)]],
    device const uchar *Ba [[buffer(4)]],
    device const uint *Wb [[buffer(5)]],
    device const uchar *Sb [[buffer(6)]],
    device const uchar *Bb [[buffer(7)]],
    device const float *X [[buffer(8)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint packed_cols = K >> 3u;
    uint t0 = tgpig.y * 8u;
    if (t0 >= T) return;

    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * ng;

    simdgroup_float8x8 mca = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcb = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[8 * 512];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 8u) {
        if (t0 + tok < T) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                uint kcol = g0 * 64u + r * 256u + f4 * 16u;
                if (kcol < K) {
                    device const float4 *xp = (device const float4 *)(X + ulong(t0 + tok) * K + kcol);
                    threadgroup half4 *sp = (threadgroup half4 *)(sX + tok * 512u + r * 256u + f4 * 16u);
                    sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 8u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint2 qa = gl_ld_u32x2_fc(Wa, wb + woff, p.w_shift_g);
            uint2 qb = gl_ld_u32x2_fc(Wb, wb + woff, p.w_shift_u);
            half da = gl_read_scalar_h_fc(Sa, gb + g, p.scale_dtype);
            half ba = gl_read_scalar_h_fc(Ba, gb + g, p.scale_dtype);
            half db = gl_read_scalar_h_fc(Sb, gb + g, p.scale_dtype);
            half bb = gl_read_scalar_h_fc(Bb, gb + g, p.scale_dtype);
            uint ko = (g - g0) * 64u + x_off_local;
            threadgroup const half *pa = sX + ulong(fc) * 512u + ko;
            threadgroup const half *pb = sX + ulong(fc + 1u) * 512u + ko;
            half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
            half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
            simdgroup_half8x8 Xm[8];
            Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
            Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
            Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
            Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
            Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
            Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
            Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
            Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
            gl_affine4_nosmem_mma8(qa, da, ba, Xm, mca);
            gl_affine4_nosmem_mma8(qb, db, bb, Xm, mcb);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ta = t0 + fc, tb = ta + 1u;
    if (row < N) {
        if (ta < T) { Ya[ulong(ta) * N + row] = mca.thread_elements()[0]; Yb[ulong(ta) * N + row] = mcb.thread_elements()[0]; }
        if (tb < T) { Ya[ulong(tb) * N + row] = mca.thread_elements()[1]; Yb[ulong(tb) * N + row] = mcb.thread_elements()[1]; }
    }
}

kernel void glimmer_affine4_regmma_g64_t16_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint packed_cols = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * ng;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[16 * 256];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok0 = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint kcol = g0 * 64u + f4 * 16u;
        if (kcol < K) {
            if (tok0 < T) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok0) * K + kcol);
                threadgroup half4 *sp = (threadgroup half4 *)(sX + tok0 * 256u + f4 * 16u);
                sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
            }
            if (tok0 + 8u < T) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok0 + 8u) * K + kcol);
                threadgroup half4 *sp = (threadgroup half4 *)(sX + (tok0 + 8u) * 256u + f4 * 16u);
                sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 4u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint2 qu = gl_ld_u32x2_fc(W, wb + woff, p.w_shift);
            half d = gl_read_scalar_h_fc(scales, gb + g, p.scale_dtype);
            half b = gl_read_scalar_h_fc(biases, gb + g, p.scale_dtype);
            uint ko = (g - g0) * 64u + x_off_local;
            simdgroup_half8x8 Xm[8];
            {
                threadgroup const half *pa = sX + ulong(fc) * 256u + ko;
                threadgroup const half *pb = sX + ulong(fc + 1u) * 256u + ko;
                half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
                half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
                Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
                Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
                Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
                Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
                Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
                Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
                Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
                Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
                gl_affine4_nosmem_mma8(qu, d, b, Xm, mc0);
            }
            {
                threadgroup const half *pa = sX + ulong(8u + fc) * 256u + ko;
                threadgroup const half *pb = sX + ulong(8u + fc + 1u) * 256u + ko;
                half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
                half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
                Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
                Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
                Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
                Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
                Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
                Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
                Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
                Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
                gl_affine4_nosmem_mma8(qu, d, b, Xm, mc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < N) {
        if (p.add_res) {
            if (fc < T) Y[ulong(fc) * N + row] += mc0.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += mc0.thread_elements()[1];
            if (8u + fc < T) Y[ulong(8u + fc) * N + row] += mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] += mc1.thread_elements()[1];
        } else {
            if (fc < T) Y[ulong(fc) * N + row] = mc0.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = mc0.thread_elements()[1];
            if (8u + fc < T) Y[ulong(8u + fc) * N + row] = mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = mc1.thread_elements()[1];
        }
    }
}

kernel void glimmer_affine4_regmma_g64_t16_swiglu_f32(
    device float *Y [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *Sg [[buffer(2)]],
    device const uchar *Bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *Su [[buffer(5)]],
    device const uchar *Bu [[buffer(6)]],
    device const float *X [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint packed_cols = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * ng;

    simdgroup_float8x8 mcg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[16 * 256];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok0 = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint kcol = g0 * 64u + f4 * 16u;
        if (kcol < K) {
            if (tok0 < T) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok0) * K + kcol);
                threadgroup half4 *sp = (threadgroup half4 *)(sX + tok0 * 256u + f4 * 16u);
                sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
            }
            if (tok0 + 8u < T) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok0 + 8u) * K + kcol);
                threadgroup half4 *sp = (threadgroup half4 *)(sX + (tok0 + 8u) * 256u + f4 * 16u);
                sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 4u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint2 qg = gl_ld_u32x2_fc(Wg, wb + woff, p.w_shift_g);
            uint2 qu = gl_ld_u32x2_fc(Wu, wb + woff, p.w_shift_u);
            half dg = gl_read_scalar_h_fc(Sg, gb + g, p.scale_dtype);
            half bg = gl_read_scalar_h_fc(Bg, gb + g, p.scale_dtype);
            half du = gl_read_scalar_h_fc(Su, gb + g, p.scale_dtype);
            half bu = gl_read_scalar_h_fc(Bu, gb + g, p.scale_dtype);
            uint ko = (g - g0) * 64u + x_off_local;
            simdgroup_half8x8 Xm[8];
            {
                threadgroup const half *pa = sX + ulong(fc) * 256u + ko;
                threadgroup const half *pb = sX + ulong(fc + 1u) * 256u + ko;
                half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
                half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
                Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
                Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
                Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
                Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
                Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
                Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
                Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
                Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
                gl_affine4_nosmem_mma8(qg, dg, bg, Xm, mcg0);
                gl_affine4_nosmem_mma8(qu, du, bu, Xm, mcu0);
            }
            {
                threadgroup const half *pa = sX + ulong(8u + fc) * 256u + ko;
                threadgroup const half *pb = sX + ulong(8u + fc + 1u) * 256u + ko;
                half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
                half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
                Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
                Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
                Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
                Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
                Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
                Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
                Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
                Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
                gl_affine4_nosmem_mma8(qg, dg, bg, Xm, mcg1);
                gl_affine4_nosmem_mma8(qu, du, bu, Xm, mcu1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < N) {
        float g0 = mcg0.thread_elements()[0], u0 = mcu0.thread_elements()[0];
        float g1 = mcg0.thread_elements()[1], u1 = mcu0.thread_elements()[1];
        float g2 = mcg1.thread_elements()[0], u2 = mcu1.thread_elements()[0];
        float g3 = mcg1.thread_elements()[1], u3 = mcu1.thread_elements()[1];
        if (fc < T) Y[ulong(fc) * N + row] = (g0 / (1.0f + exp(-g0))) * u0;
        if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = (g1 / (1.0f + exp(-g1))) * u1;
        if (8u + fc < T) Y[ulong(8u + fc) * N + row] = (g2 / (1.0f + exp(-g2))) * u2;
        if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = (g3 / (1.0f + exp(-g3))) * u3;
    }
}

kernel void glimmer_affine4_gemm_g64_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint nb = K >> 5u;
    uint ng = K >> 6u;
    uint packed_cols = K >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lr_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
    threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);

    ulong w_row_base = ulong(row_g) * packed_cols;
    ulong g_row_base = ulong(row_g) * ng;

    for (uint b = 0u; b < nb; ++b) {
        ulong g = g_row_base + (b >> 1u);
        half d = read_scalar_h(scales, g, p.scale_dtype);
        half mn = read_scalar_h(biases, g, p.scale_dtype);
        uint2 qu = gl_ld_u32x2(W, w_row_base + b * 4u + hi_w * 2u, p.w_shift);
        half4 v0 = fma(half4(ushort4(qu.x & 15u, (qu.x >> 4u) & 15u, (qu.x >> 8u) & 15u, (qu.x >> 12u) & 15u)), d, mn);
        half4 v1 = fma(half4(ushort4((qu.x >> 16u) & 15u, (qu.x >> 20u) & 15u, (qu.x >> 24u) & 15u, (qu.x >> 28u) & 15u)), d, mn);
        half4 v2 = fma(half4(ushort4(qu.y & 15u, (qu.y >> 4u) & 15u, (qu.y >> 8u) & 15u, (qu.y >> 12u) & 15u)), d, mn);
        half4 v3 = fma(half4(ushort4((qu.y >> 16u) & 15u, (qu.y >> 20u) & 15u, (qu.y >> 24u) & 15u, (qu.y >> 28u) & 15u)), d, mn);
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
        sa_base[0] = v0; sa_base[1] = v1;
        sa_base[128] = v2; sa_base[129] = v3;
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }

    if (p.add_res == 0u && m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = smem;
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32u;
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint lm = idx >> 6u, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (p.add_res) Y[ulong(gm) * N + gn] += v;
                    else Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void glimmer_affine4_matvec_f32(
    device float *y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *x [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;

    uint packed_cols = p.K >> 3;
    uint n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc = 0.0f;
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 3;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        device const float *xp = x + col0;
        float4 xv0 = *(device const float4 *)(xp);
        float4 xv1 = *(device const float4 *)(xp + 4);
        float4 wv0 = float4(float(pk & 0xFu),
                            float((pk >> 4) & 0xFu),
                            float((pk >> 8) & 0xFu),
                            float((pk >> 12) & 0xFu)) * s + b;
        float4 wv1 = float4(float((pk >> 16) & 0xFu),
                            float((pk >> 20) & 0xFu),
                            float((pk >> 24) & 0xFu),
                            float((pk >> 28) & 0xFu)) * s + b;
        acc += dot(wv0, xv0) + dot(wv1, xv1);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_affine4_matmul_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg;
    uint t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);

    uint packed_cols = p.K >> 3;
    uint n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 3;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        float4 wv0 = float4(float(pk & 0xFu),
                            float((pk >> 4) & 0xFu),
                            float((pk >> 8) & 0xFu),
                            float((pk >> 12) & 0xFu)) * s + b;
        float4 wv1 = float4(float((pk >> 16) & 0xFu),
                            float((pk >> 20) & 0xFu),
                            float((pk >> 24) & 0xFu),
                            float((pk >> 28) & 0xFu)) * s + b;
        for (uint ti = 0u; ti < tn; ti++) {
            device const float *xp = X + ulong(t0 + ti) * p.K + col0;
            float4 xv0 = *(device const float4 *)(xp);
            float4 xv1 = *(device const float4 *)(xp + 4);
            acc[ti] += dot(wv0, xv0) + dot(wv1, xv1);
        }
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

kernel void glimmer_affine8_matvec_f32(
    device float *y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *x [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;

    uint packed_cols = p.K >> 2;
    uint n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc = 0.0f;
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 2;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        float4 wv = float4(float(pk & 0xFFu),
                           float((pk >> 8) & 0xFFu),
                           float((pk >> 16) & 0xFFu),
                           float((pk >> 24) & 0xFFu)) * s + b;
        float4 xv = *(device const float4 *)(x + col0);
        acc += dot(wv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_affine8_matmul_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg;
    uint t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);

    uint packed_cols = p.K >> 2;
    uint n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 2;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        float4 wv = float4(float(pk & 0xFFu),
                           float((pk >> 8) & 0xFFu),
                           float((pk >> 16) & 0xFFu),
                           float((pk >> 24) & 0xFFu)) * s + b;
        for (uint ti = 0u; ti < tn; ti++) {
            float4 xv = *(device const float4 *)(X + ulong(t0 + ti) * p.K + col0);
            acc[ti] += dot(wv, xv);
        }
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

/* ============================================================================
 * Unquantized Dense Matvec / Matmul (BF16 / F16 / F32)
 * ============================================================================ */

kernel void glimmer_dense_matvec_f32(
    device float *y [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *x [[buffer(2)]],
    constant glimmer_dense_params_t &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;

    ulong row_base = ulong(row) * p.K;
    float acc = 0.0f;
    for (uint col = lane; col < p.K; col += 32u) {
        acc += read_scalar(W, row_base + col, p.dtype) * x[col];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_dense_matmul_f32(
    device float *Y [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *X [[buffer(2)]],
    constant glimmer_dense_params_t &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg;
    uint t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);

    ulong row_base = ulong(row) * p.K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = lane; col < p.K; col += 32u) {
        float w = read_scalar(W, row_base + col, p.dtype);
        for (uint ti = 0u; ti < tn; ti++) {
            acc[ti] += w * X[ulong(t0 + ti) * p.K + col];
        }
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

/* ============================================================================
 * DFlash-2 fractional_q4 Matvec / Matmul
 *   weight_packed: [N, K/2] uint8 (low nibble = even col, high nibble = odd col)
 *   weight_scale:  [N, K/group_size] F16
 *   weight_offset: [N, K/group_size] F16
 *   w = (q + offset) * scale
 * ============================================================================ */

kernel void glimmer_fq4_regmma_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint n_groups = K / p.group_size;
    uint gs_chunks = p.group_size >> 6u;
    uint packed_cols = K >> 3u;
    uint t0 = tgpig.y * 8u;
    if (t0 >= T) return;

    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    ushort row_base_lane = lane & ~9u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * n_groups;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[8 * 512];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 8u) {
        if (t0 + tok < T) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                uint kcol = g0 * 64u + r * 256u + f4 * 16u;
                if (kcol < K) {
                    device const float4 *xp = (device const float4 *)(X + ulong(t0 + tok) * K + kcol);
                    threadgroup half4 *sp = (threadgroup half4 *)(sX + tok * 512u + r * 256u + f4 * 16u);
                    sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 8u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint g_idx = g / gs_chunks;
            uint2 qu = gl_ld_u32x2(W, wb + woff, p.w_shift);
            half d = as_type<half>(ld_u16_unaligned(scales + (gb + g_idx) * 2u));
            half b = as_type<half>(ld_u16_unaligned(offsets + (gb + g_idx) * 2u)) * d;
            uint ko = (g - g0) * 64u + x_off_local;
            threadgroup const half *pa = sX + ulong(fc) * 512u + ko;
            threadgroup const half *pb = sX + ulong(fc + 1u) * 512u + ko;
            half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
            half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
            simdgroup_half8x8 Xm[8];
            Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
            Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
            Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
            Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
            Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
            Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
            Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
            Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
            gl_affine4_nosmem_mma8(qu, d, b, Xm, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ta = t0 + fc, tb = ta + 1u;
    if (row < N) {
        if (p.add_res) {
            if (ta < T) Y[ulong(ta) * N + row] += mc.thread_elements()[0];
            if (tb < T) Y[ulong(tb) * N + row] += mc.thread_elements()[1];
        } else {
            if (ta < T) Y[ulong(ta) * N + row] = mc.thread_elements()[0];
            if (tb < T) Y[ulong(tb) * N + row] = mc.thread_elements()[1];
        }
    }
}

kernel void glimmer_fq4_regmma_swiglu_f32(
    device float *Y [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *Sg [[buffer(2)]],
    device const uchar *Og [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *Su [[buffer(5)]],
    device const uchar *Ou [[buffer(6)]],
    device const float *X [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint n_groups = K / p.group_size;
    uint gs_chunks = p.group_size >> 6u;
    uint packed_cols = K >> 3u;
    uint t0 = tgpig.y * 8u;
    if (t0 >= T) return;

    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * n_groups;

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[8 * 512];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 8u) {
        if (t0 + tok < T) {
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                uint kcol = g0 * 64u + r * 256u + f4 * 16u;
                if (kcol < K) {
                    device const float4 *xp = (device const float4 *)(X + ulong(t0 + tok) * K + kcol);
                    threadgroup half4 *sp = (threadgroup half4 *)(sX + tok * 512u + r * 256u + f4 * 16u);
                    sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 8u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint g_idx = g / gs_chunks;
            uint2 qg = gl_ld_u32x2(Wg, wb + woff, p.w_shift_g);
            uint2 qu = gl_ld_u32x2(Wu, wb + woff, p.w_shift_u);
            half dg = as_type<half>(ld_u16_unaligned(Sg + (gb + g_idx) * 2u));
            half bg = as_type<half>(ld_u16_unaligned(Og + (gb + g_idx) * 2u)) * dg;
            half du = as_type<half>(ld_u16_unaligned(Su + (gb + g_idx) * 2u));
            half bu = as_type<half>(ld_u16_unaligned(Ou + (gb + g_idx) * 2u)) * du;
            uint ko = (g - g0) * 64u + x_off_local;
            threadgroup const half *pa = sX + ulong(fc) * 512u + ko;
            threadgroup const half *pb = sX + ulong(fc + 1u) * 512u + ko;
            half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
            half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
            simdgroup_half8x8 Xm[8];
            Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
            Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
            Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
            Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
            Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
            Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
            Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
            Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
            gl_affine4_nosmem_mma8(qg, dg, bg, Xm, mcg);
            gl_affine4_nosmem_mma8(qu, du, bu, Xm, mcu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ta = t0 + fc, tb = ta + 1u;
    if (row < N) {
        float g0 = mcg.thread_elements()[0], u0 = mcu.thread_elements()[0];
        float g1 = mcg.thread_elements()[1], u1 = mcu.thread_elements()[1];
        if (ta < T) Y[ulong(ta) * N + row] = (g0 / (1.0f + exp(-g0))) * u0;
        if (tb < T) Y[ulong(tb) * N + row] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

kernel void glimmer_fq4_regmma_t16_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u;
    uint n_groups = K / p.group_size;
    uint gs_chunks = p.group_size >> 6u;
    uint packed_cols = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    ushort cc = fc >> 1u;
    ushort row_base_lane = lane & ~9u;
    uint row = tgpig.x * 32u + sg * 8u + fr;
    uint ir = min(row, N - 1u);
    ulong wb = ulong(ir) * packed_cols;
    ulong gb = ulong(ir) * n_groups;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half sX[16 * 256];
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint tok0 = tid >> 4u;
    uint f4 = tid & 15u;

    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint kcol = g0 * 64u + f4 * 16u;
        if (kcol < K) {
            if (tok0 < T) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok0) * K + kcol);
                threadgroup half4 *sp = (threadgroup half4 *)(sX + tok0 * 256u + f4 * 16u);
                sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
            }
            if (tok0 + 8u < T) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok0 + 8u) * K + kcol);
                threadgroup half4 *sp = (threadgroup half4 *)(sX + (tok0 + 8u) * 256u + f4 * 16u);
                sp[0] = half4(xp[0]); sp[1] = half4(xp[1]); sp[2] = half4(xp[2]); sp[3] = half4(xp[3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g_end = min(g0 + 4u, ng);
        for (uint g = g0; g < g_end; ++g) {
            ulong woff = g * 8u + cc * 2u;
            uint g_idx = g / gs_chunks;
            uint2 qu = gl_ld_u32x2(W, wb + woff, p.w_shift);
            half d = as_type<half>(ld_u16_unaligned(scales + (gb + g_idx) * 2u));
            half b = as_type<half>(ld_u16_unaligned(offsets + (gb + g_idx) * 2u)) * d;
            uint ko = (g - g0) * 64u + x_off_local;
            simdgroup_half8x8 Xm[8];
            {
                threadgroup const half *pa = sX + ulong(fc) * 256u + ko;
                threadgroup const half *pb = sX + ulong(fc + 1u) * 256u + ko;
                half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
                half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
                Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
                Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
                Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
                Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
                Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
                Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
                Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
                Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
                gl_affine4_nosmem_mma8(qu, d, b, Xm, mc0);
            }
            {
                threadgroup const half *pa = sX + ulong(8u + fc) * 256u + ko;
                threadgroup const half *pb = sX + ulong(8u + fc + 1u) * 256u + ko;
                half4 a0 = *(threadgroup const half4 *)(pa), a1 = *(threadgroup const half4 *)(pa + 8u);
                half4 b0 = *(threadgroup const half4 *)(pb), b1 = *(threadgroup const half4 *)(pb + 8u);
                Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
                Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
                Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
                Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
                Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
                Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
                Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
                Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
                gl_affine4_nosmem_mma8(qu, d, b, Xm, mc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < N) {
        if (p.add_res) {
            if (fc < T) Y[ulong(fc) * N + row] += mc0.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += mc0.thread_elements()[1];
            if (8u + fc < T) Y[ulong(8u + fc) * N + row] += mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] += mc1.thread_elements()[1];
        } else {
            if (fc < T) Y[ulong(fc) * N + row] = mc0.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = mc0.thread_elements()[1];
            if (8u + fc < T) Y[ulong(8u + fc) * N + row] = mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = mc1.thread_elements()[1];
        }
    }
}

kernel void glimmer_fq4_gemm_f32(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint nb = K >> 5u;
    uint n_groups = K / p.group_size;
    uint gs_b = p.group_size >> 5u;
    uint packed_cols = K >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lr_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
    threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);

    ulong w_row_base = ulong(row_g) * packed_cols;
    ulong g_row_base = ulong(row_g) * n_groups;

    for (uint b = 0u; b < nb; ++b) {
        ulong g = g_row_base + (b / gs_b);
        half d = as_type<half>(ld_u16_unaligned(scales + g * 2u));
        half mn = as_type<half>(ld_u16_unaligned(offsets + g * 2u)) * d;
        uint2 qu = gl_ld_u32x2(W, w_row_base + b * 4u + hi_w * 2u, p.w_shift);
        half4 v0 = fma(half4(ushort4(qu.x & 15u, (qu.x >> 4u) & 15u, (qu.x >> 8u) & 15u, (qu.x >> 12u) & 15u)), d, mn);
        half4 v1 = fma(half4(ushort4((qu.x >> 16u) & 15u, (qu.x >> 20u) & 15u, (qu.x >> 24u) & 15u, (qu.x >> 28u) & 15u)), d, mn);
        half4 v2 = fma(half4(ushort4(qu.y & 15u, (qu.y >> 4u) & 15u, (qu.y >> 8u) & 15u, (qu.y >> 12u) & 15u)), d, mn);
        half4 v3 = fma(half4(ushort4((qu.y >> 16u) & 15u, (qu.y >> 20u) & 15u, (qu.y >> 24u) & 15u, (qu.y >> 28u) & 15u)), d, mn);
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
        sa_base[0] = v0; sa_base[1] = v1;
        sa_base[128] = v2; sa_base[129] = v3;
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }

    if (p.add_res == 0u && m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = smem;
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32u;
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint lm = idx >> 6u, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (p.add_res) Y[ulong(gm) * N + gn] += v;
                    else Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void glimmer_fq4_matvec_f32(
    device float *y [[buffer(0)]],
    device const uchar *w_packed [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const float *x [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;

    uint byte_cols = p.K >> 1;
    uint n_groups = p.K / p.group_size;
    device const uchar *wp = w_packed + ulong(row) * byte_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc = 0.0f;
    if ((p.group_size & 7u) == 0u && (p.K & 7u) == 0u) {
        uint gs_bytes = p.group_size >> 1;
        for (uint g = 0u; g < n_groups; g++) {
            float s = float(as_type<half>(ld_u16_unaligned(scales + (g_base + g) * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + (g_base + g) * 2u)));
            float gacc = 0.0f;
            float gsx = 0.0f;
            uint b0 = g * gs_bytes;
            uint bend = b0 + gs_bytes;
            for (uint bc = b0 + lane * 4u; bc < bend; bc += 128u) {
                uint col0 = bc << 1;
                packed_uchar4 b = *(device const packed_uchar4 *)(wp + bc);
                device const float *xp = x + col0;
                float4 x0 = *(device const float4 *)(xp);
                float4 x1 = *(device const float4 *)(xp + 4u);
                float4 q0 = float4(float(b[0] & 0xFu), float(b[0] >> 4),
                                   float(b[1] & 0xFu), float(b[1] >> 4));
                float4 q1 = float4(float(b[2] & 0xFu), float(b[2] >> 4),
                                   float(b[3] & 0xFu), float(b[3] >> 4));
                gacc += dot(q0, x0) + dot(q1, x1);
                gsx += (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
            }
            acc += (gacc + o * gsx) * s;
        }
    } else {
        for (uint bc = lane; bc < byte_cols; bc += 32u) {
            uint col0 = bc << 1;
            ulong g = g_base + (col0 / p.group_size);
            float s = float(as_type<half>(ld_u16_unaligned(scales + g * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + g * 2u)));
            uchar b = wp[bc];
            float w0 = (float(b & 0xFu) + o) * s;
            float w1 = (float(b >> 4) + o) * s;
            acc += w0 * x[col0] + w1 * x[col0 + 1u];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_fq4_matmul_f32(
    device float *Y [[buffer(0)]],
    device const uchar *w_packed [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const float *X [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg;
    uint t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);

    uint byte_cols = p.K >> 1;
    uint n_groups = p.K / p.group_size;
    device const uchar *wp = w_packed + ulong(row) * byte_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if ((p.group_size & 7u) == 0u && (p.K & 7u) == 0u) {
        uint gs_bytes = p.group_size >> 1;
        for (uint g = 0u; g < n_groups; g++) {
            float s = float(as_type<half>(ld_u16_unaligned(scales + (g_base + g) * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + (g_base + g) * 2u)));
            float gacc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float gsx[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            uint b0 = g * gs_bytes;
            uint bend = b0 + gs_bytes;
            for (uint bc = b0 + lane * 4u; bc < bend; bc += 128u) {
                uint col0 = bc << 1;
                packed_uchar4 b = *(device const packed_uchar4 *)(wp + bc);
                float4 q0 = float4(float(b[0] & 0xFu), float(b[0] >> 4),
                                   float(b[1] & 0xFu), float(b[1] >> 4));
                float4 q1 = float4(float(b[2] & 0xFu), float(b[2] >> 4),
                                   float(b[3] & 0xFu), float(b[3] >> 4));
                for (uint ti = 0u; ti < tn; ti++) {
                    device const float *xp = X + ulong(t0 + ti) * p.K + col0;
                    float4 x0 = *(device const float4 *)(xp);
                    float4 x1 = *(device const float4 *)(xp + 4u);
                    gacc[ti] += dot(q0, x0) + dot(q1, x1);
                    gsx[ti] += (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                }
            }
            for (uint ti = 0u; ti < tn; ti++) {
                acc[ti] += (gacc[ti] + o * gsx[ti]) * s;
            }
        }
    } else {
        for (uint bc = lane; bc < byte_cols; bc += 32u) {
            uint col0 = bc << 1;
            ulong g = g_base + (col0 / p.group_size);
            float s = float(as_type<half>(ld_u16_unaligned(scales + g * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + g * 2u)));
            uchar b = wp[bc];
            float w0 = (float(b & 0xFu) + o) * s;
            float w1 = (float(b >> 4) + o) * s;
            for (uint ti = 0u; ti < tn; ti++) {
                device const float *xp = X + ulong(t0 + ti) * p.K + col0;
                acc[ti] += w0 * xp[0] + w1 * xp[1];
            }
        }
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

/* ============================================================================
 * Embedding Lookup (Affine4, Affine8, or Dense)
 * ============================================================================ */

kernel void glimmer_embed_f32(
    device float *out [[buffer(0)]],
    device const int *tokens [[buffer(1)]],
    device const uchar *W [[buffer(2)]],
    device const uchar *scales [[buffer(3)]],
    device const uchar *biases [[buffer(4)]],
    constant glimmer_embed_params_t &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.T || col >= p.hidden) return;

    int tid = tokens[row];
    uint utid = (tid >= 0 && uint(tid) < p.vocab) ? uint(tid) : 0u;
    ulong out_idx = ulong(row) * p.hidden + col;

    if (p.bits == 0u) {
        out[out_idx] = read_scalar(W, ulong(utid) * p.hidden + col, p.scale_dtype);
    } else if (p.bits == 4u) {
        uint packed_cols = p.hidden >> 3;
        uint n_groups = p.hidden / p.group_size;
        uint pk = ld_u32_unaligned(W + (ulong(utid) * packed_cols + (col >> 3)) * 4u);
        uint q = (pk >> ((col & 7u) * 4u)) & 0xFu;
        ulong g = ulong(utid) * n_groups + (col / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        out[out_idx] = float(q) * s + b;
    } else {
        uint packed_cols = p.hidden >> 2;
        uint n_groups = p.hidden / p.group_size;
        uint pk = ld_u32_unaligned(W + (ulong(utid) * packed_cols + (col >> 2)) * 4u);
        uint q = (pk >> ((col & 3u) * 8u)) & 0xFFu;
        ulong g = ulong(utid) * n_groups + (col / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        out[out_idx] = float(q) * s + b;
    }
}

/* ============================================================================
 * RMSNorm (Unweighted, Weighted, Centered 1+w, optional residual add)
 * ============================================================================ */

kernel void glimmer_rmsnorm_f32(
    device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    constant glimmer_norm_params_t &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.T) return;
    threadgroup float smem[8];
    device const float *xr = x + ulong(row) * p.hidden;
    device float *yr = out + ulong(row) * p.hidden;

    float sq = 0.0f;
    for (uint c = tid; c < p.hidden; c += 256u) {
        float v = xr[c];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; i++) total += smem[i];
        smem[0] = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];

    for (uint c = tid; c < p.hidden; c += 256u) {
        float sc = 1.0f;
        if (p.mode == 1u) {
            sc = read_scalar(w, c, p.w_dtype);
        } else if (p.mode == 2u) {
            sc = 1.0f + read_scalar(w, c, p.w_dtype);
        }
        float val = xr[c] * inv * sc;
        if (p.add_res) yr[c] += val;
        else yr[c] = val;
    }
}

kernel void glimmer_norm_add_norm_f32(
    device float *x_res [[buffer(0)]],
    device const float *y_sub [[buffer(1)]],
    device float *norm_out [[buffer(2)]],
    device const uchar *w1 [[buffer(3)]],
    device const uchar *w2 [[buffer(4)]],
    device float *captured [[buffer(5)]],
    constant glimmer_norm_add_norm_params_t &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.T) return;
    threadgroup float smem[8];
    device float *xr = x_res + ulong(row) * p.hidden;
    device const float *yr = y_sub + ulong(row) * p.hidden;
    device float *nr = norm_out + ulong(row) * p.hidden;

    float sq1 = 0.0f;
    uint H4 = p.hidden >> 2u;
    if ((p.hidden & 3u) == 0u) {
        device const float4 *y4 = (device const float4 *)yr;
        for (uint c4 = tid; c4 < H4; c4 += 256u) {
            float4 v = y4[c4];
            sq1 += dot(v, v);
        }
    } else {
        for (uint c = tid; c < p.hidden; c += 256u) {
            float v = yr[c];
            sq1 += v * v;
        }
    }
    sq1 = simd_sum(sq1);
    if (lane == 0u) smem[sg] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrt(tot / float(p.hidden) + p.eps1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = smem[0];

    float sq2 = 0.0f;
    ulong cap_base = (p.capture_slot >= 0) ? ((ulong(row) * p.n_target_layers + uint(p.capture_slot)) * p.hidden) : 0ULL;
    for (uint c = tid; c < p.hidden; c += 256u) {
        float sc = 1.0f;
        if (p.mode1 == 1u) sc = read_scalar(w1, c, p.w1_dtype);
        else if (p.mode1 == 2u) sc = 1.0f + read_scalar(w1, c, p.w1_dtype);
        float h = xr[c] + yr[c] * inv1 * sc;
        xr[c] = h;
        if (p.capture_slot >= 0) captured[cap_base + c] = h;
        sq2 += h * h;
    }

    if (!p.has_norm2) return;
    sq2 = simd_sum(sq2);
    if (lane == 0u) smem[sg] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrt(tot / float(p.hidden) + p.eps2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = smem[0];

    for (uint c = tid; c < p.hidden; c += 256u) {
        float sc = 1.0f;
        if (p.mode2 == 1u) sc = read_scalar(w2, c, p.w2_dtype);
        else if (p.mode2 == 2u) sc = 1.0f + read_scalar(w2, c, p.w2_dtype);
        nr[c] = xr[c] * inv2 * sc;
    }
}

/* Fused QK RMSNorm (+ Q scale) + Half-Split RoPE + BF16 KV cache store */
kernel void glimmer_qk_norm_rope_kv_f32(
    device float *Q [[buffer(0)]],
    device float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device bfloat *kv_cache [[buffer(3)]],
    constant glimmer_qknrk_params_t &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint total_q = p.T * p.n_heads;
    uint total_all = total_q + p.T * p.n_kv_heads;
    if (tg_id >= total_all) return;

    bool is_q = (tg_id < total_q);
    uint local_id = is_q ? tg_id : (tg_id - total_q);
    uint heads = is_q ? p.n_heads : p.n_kv_heads;
    uint row = local_id / heads;
    uint h = local_id % heads;
    uint kv_dim = p.n_kv_heads * p.head_dim;

    device float *vec = (is_q ? Q : K) + (ulong(row) * heads + h) * p.head_dim;
    float mult = is_q ? p.qk_scale : 1.0f;

    threadgroup float tmp[256];
    threadgroup float smem[8];

    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float v = vec[d];
        tmp[d] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = smem[0] + smem[1] + smem[2] + smem[3];
        smem[0] = rsqrt(total / float(p.head_dim) + p.eps) * mult;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];

    for (uint d = tid; d < p.head_dim; d += 128u) tmp[d] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_d = p.head_dim >> 1u;
    if (p.rope_theta > 0.0f) {
        float pos = float(p.start_pos + row);
        float neg_log2_theta = -log2(p.rope_theta) / float(p.head_dim);
        for (uint pair = tid; pair < half_d; pair += 128u) {
            float freq = exp2(float(2u * pair) * neg_log2_theta);
            float angle = pos * freq;
            float c = cos(angle);
            float s = sin(angle);
            float x0 = tmp[pair];
            float x1 = tmp[pair + half_d];
            tmp[pair] = x0 * c - x1 * s;
            tmp[pair + half_d] = x1 * c + x0 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q) {
        for (uint d = tid; d < p.head_dim; d += 128u) vec[d] = tmp[d];
    } else {
        uint abs_pos = p.start_pos + row;
        if (abs_pos < p.max_ctx) {
            device const float *v_src = V + (ulong(row) * p.n_kv_heads + h) * p.head_dim;
            if (FC_KV_INT8) {
                float ak = 0.0f, av = 0.0f;
                for (uint d = tid; d < p.head_dim; d += 128u) {
                    ak = max(ak, abs(tmp[d]));
                    av = max(av, abs(v_src[d]));
                }
                ak = simd_max(ak);
                av = simd_max(av);
                if (lane == 0u) { smem[sg] = ak; smem[4u + sg] = av; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float mk = max(max(smem[0], smem[1]), max(smem[2], smem[3]));
                    float mv = max(max(smem[4], smem[5]), max(smem[6], smem[7]));
                    float sk = (mk > 1e-5f) ? float(half(min(mk / 127.0f, 65000.0f))) : 0.0f;
                    float sv = (mv > 1e-5f) ? float(half(min(mv / 127.0f, 65000.0f))) : 0.0f;
                    smem[0] = sk;
                    smem[1] = sv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_sk = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;
                float inv_sv = (smem[1] > 0.0f) ? (1.0f / smem[1]) : 0.0f;
                uint kv_stride = (2u * kv_dim + 4u * p.n_kv_heads + 15u) & ~15u;
                device uchar *tok_ptr = reinterpret_cast<device uchar *>(kv_cache) + ulong(abs_pos) * kv_stride;
                device char *dst_k = reinterpret_cast<device char *>(tok_ptr + ulong(h) * p.head_dim);
                device char *dst_v = reinterpret_cast<device char *>(tok_ptr + kv_dim + ulong(h) * p.head_dim);
                for (uint d = tid; d < p.head_dim; d += 128u) {
                    dst_k[d] = char(clamp(rint(tmp[d] * inv_sk), -127.0f, 127.0f));
                    dst_v[d] = char(clamp(rint(v_src[d] * inv_sv), -127.0f, 127.0f));
                }
                if (tid == 0u) {
                    device half *sk_ptr = reinterpret_cast<device half *>(tok_ptr + 2u * kv_dim);
                    sk_ptr[h] = half(smem[0]);
                    sk_ptr[p.n_kv_heads + h] = half(smem[1]);
                }
            } else {
                device bfloat *dst_k = kv_cache + ulong(abs_pos) * 2u * kv_dim + ulong(h) * p.head_dim;
                device bfloat *dst_v = dst_k + kv_dim;
                for (uint d = tid; d < p.head_dim; d += 128u) {
                    dst_k[d] = bfloat(tmp[d]);
                    dst_v[d] = bfloat(v_src[d]);
                }
            }
        }
    }
}

/* ============================================================================
 * QK RMSNorm + Optional Scale / Weights + Half-Split RoPE
 * ============================================================================ */

kernel void glimmer_qk_norm_f32(
    device float *Q [[buffer(0)]],
    device float *K [[buffer(1)]],
    device const uchar *q_w [[buffer(2)]],
    device const uchar *k_w [[buffer(3)]],
    constant glimmer_qk_norm_params_t &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint total_q = p.T * p.n_heads;
    uint total_all = total_q + p.T * p.n_kv_heads;
    if (tg_id >= total_all) return;

    bool is_q = (tg_id < total_q);
    uint local_id = is_q ? tg_id : (tg_id - total_q);
    uint heads = is_q ? p.n_heads : p.n_kv_heads;
    uint row = local_id / heads;
    uint h = local_id % heads;

    device float *vec = (is_q ? Q : K) + (ulong(row) * heads + h) * p.head_dim;
    device const uchar *wbuf = is_q ? q_w : k_w;
    float mult = is_q ? p.qk_scale : 1.0f;

    threadgroup float smem[4];
    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float v = vec[d];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = smem[0] + smem[1] + smem[2] + smem[3];
        smem[0] = rsqrt(total / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0] * mult;

    for (uint d = tid; d < p.head_dim; d += 128u) {
        float wt = p.has_weights ? read_scalar(wbuf, d, p.pad) : 1.0f;
        vec[d] = vec[d] * inv * wt;
    }
}

kernel void glimmer_rope_half_split_f32(
    device float *X [[buffer(0)]],
    constant glimmer_rope_params_t &p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint pair = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    uint half_d = p.head_dim >> 1;
    if (t >= p.T || h >= p.n_heads || pair >= half_d) return;
    if (p.rope_theta <= 0.0f) return;

    float pos = float(p.start_pos + t);
    float freq = 1.0f / pow(p.rope_theta, float(2u * pair) / float(p.head_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);

    device float *vec = X + (ulong(t) * p.n_heads + h) * p.head_dim;
    float x0 = vec[pair];
    float x1 = vec[pair + half_d];
    vec[pair] = x0 * c - x1 * s;
    vec[pair + half_d] = x1 * c + x0 * s;
}

/* ============================================================================
 * Store Layer KV into BF16 Cache [pos][2][n_kv_heads][head_dim]
 * ============================================================================ */

kernel void glimmer_kv_store_bf16(
    device bfloat *kv_cache [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    constant glimmer_kv_store_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (t >= p.T || idx >= kv_dim) return;

    uint pos = p.start_pos + t;
    if (pos >= p.max_ctx) return;

    device bfloat *dst = kv_cache + ulong(pos) * 2u * kv_dim;
    dst[idx] = bfloat(K[ulong(t) * kv_dim + idx]);
    dst[kv_dim + idx] = bfloat(V[ulong(t) * kv_dim + idx]);
}

/* ============================================================================
 * GQA Causal / Sliding-Window Attention + Optional Sigmoid Gate
 * ============================================================================ */

kernel void glimmer_attn_splitk_f32(
    device float *parts [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const uchar *kv_cache [[buffer(2)]],
    constant glimmer_attn_sk_params_t &p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x;
    uint t = tg_id.y;
    uint s_id = tg_id.z;
    if (h >= p.n_heads || t >= p.T || s_id >= p.n_splits) return;

    uint gqa_ratio = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa_ratio;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint q_pos = p.start_pos + t;
    uint k_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                       ? (q_pos + 1u - p.sliding_window)
                       : 0u;
    uint total_k = q_pos + 1u - k_start;
    uint chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint sp_lo = k_start + s_id * chunk;
    uint sp_hi = min(sp_lo + chunk, q_pos + 1u);

    ulong p_idx = ((ulong(t) * p.n_heads + h) * p.n_splits + s_id) * p.part_stride;
    device float *out_p = parts + p_idx;

    if (sp_lo >= sp_hi) {
        if (tid == 0u) {
            out_p[0] = -1e30f;
            out_p[1] = 0.0f;
        }
        return;
    }

    float score_scale = rsqrt(float(p.head_dim));
    device const float *q_ptr = Q + (ulong(t) * p.n_heads + h) * p.head_dim;
    device const bfloat *kv_bf = reinterpret_cast<device const bfloat *>(kv_cache);

    bool has_val = false;
    float row_max = -1e30f;
    float row_sum = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_reg = (p.head_dim + 31u) >> 5;
    if (n_reg > 8u) n_reg = 8u;

    if (p.head_dim == 128u) {
        uint d0 = lane << 2u;
        float4 q4 = *(device const float4 *)(q_ptr + d0);
        float4 o4 = float4(0.0f);
        ulong k_off_h = ulong(kvh) * 128u + d0;
        if (FC_KV_INT8) {
            uint kv_stride = (2u * kv_dim + 4u * p.n_kv_heads + 15u) & ~15u;
            for (uint kp = sp_lo + sg; kp < sp_hi; kp += 4u) {
                device const uchar *tok_ptr = kv_cache + ulong(kp) * kv_stride;
                device const half *sk_ptr = reinterpret_cast<device const half *>(tok_ptr + 2u * kv_dim);
                float sk = float(sk_ptr[kvh]);
                float sv = float(sk_ptr[p.n_kv_heads + kvh]);
                char4 kc = *(device const char4 *)(tok_ptr + k_off_h);
                float4 k4 = float4(kc) * sk;
                float dot_qk = simd_sum(dot(q4, k4)) * score_scale;
                float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
                float alpha = has_val ? exp(row_max - new_max) : 0.0f;
                float w = exp(dot_qk - new_max);
                row_sum = row_sum * alpha + w;
                row_max = new_max;
                has_val = true;
                char4 vc = *(device const char4 *)(tok_ptr + kv_dim + k_off_h);
                float4 v4 = float4(vc) * sv;
                o4 = o4 * alpha + w * v4;
            }
        } else {
            for (uint kp = sp_lo + sg; kp < sp_hi; kp += 4u) {
                device const bfloat *base = kv_bf + ulong(kp) * 2u * kv_dim + k_off_h;
                float4 k4 = float4(*(device const bfloat4 *)(base));
                float dot_qk = simd_sum(dot(q4, k4)) * score_scale;
                float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
                float alpha = has_val ? exp(row_max - new_max) : 0.0f;
                float w = exp(dot_qk - new_max);
                row_sum = row_sum * alpha + w;
                row_max = new_max;
                has_val = true;
                float4 v4 = float4(*(device const bfloat4 *)(base + kv_dim));
                o4 = o4 * alpha + w * v4;
            }
        }
        o_reg[0] = o4.x; o_reg[1] = o4.y; o_reg[2] = o4.z; o_reg[3] = o4.w;
    } else {
        float q_reg[8];
        for (uint r = 0u; r < n_reg; r++) {
            uint d = lane + r * 32u;
            q_reg[r] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
        }
        for (uint kp = sp_lo + sg; kp < sp_hi; kp += 4u) {
            device const bfloat *k_ptr = kv_bf + ulong(kp) * 2u * kv_dim + kvh * p.head_dim;
            float dot_qk = 0.0f;
            for (uint r = 0u; r < n_reg; r++) {
                uint d = lane + r * 32u;
                if (d < p.head_dim) dot_qk += q_reg[r] * float(k_ptr[d]);
            }
            dot_qk = simd_sum(dot_qk) * score_scale;
            float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
            float alpha = has_val ? exp(row_max - new_max) : 0.0f;
            float w = exp(dot_qk - new_max);
            row_sum = row_sum * alpha + w;
            row_max = new_max;
            has_val = true;
            device const bfloat *v_ptr = k_ptr + kv_dim;
            for (uint r = 0u; r < n_reg; r++) {
                uint d = lane + r * 32u;
                if (d < p.head_dim) o_reg[r] = o_reg[r] * alpha + w * float(v_ptr[d]);
            }
        }
    }

    threadgroup float sg_max[4];
    threadgroup float sg_sum[4];
    threadgroup float sg_out[4 * 256];
    if (lane == 0u) {
        sg_max[sg] = has_val ? row_max : -1e30f;
        sg_sum[sg] = has_val ? row_sum : 0.0f;
    }
    if (p.head_dim == 128u) {
        uint d0 = lane << 2u;
        sg_out[sg * 256u + d0 + 0u] = o_reg[0];
        sg_out[sg * 256u + d0 + 1u] = o_reg[1];
        sg_out[sg * 256u + d0 + 2u] = o_reg[2];
        sg_out[sg * 256u + d0 + 3u] = o_reg[3];
    } else {
        for (uint r = 0u; r < n_reg; r++) {
            uint d = lane + r * 32u;
            if (d < p.head_dim) sg_out[sg * 256u + d] = o_reg[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -1e30f;
    bool any_sg = false;
    for (uint s = 0u; s < 4u; s++) {
        if (sg_sum[s] > 0.0f) {
            g_max = any_sg ? max(g_max, sg_max[s]) : sg_max[s];
            any_sg = true;
        }
    }
    float g_sum = 0.0f;
    float scales_s[4];
    for (uint s = 0u; s < 4u; s++) {
        float sc = (sg_sum[s] > 0.0f) ? exp(sg_max[s] - g_max) : 0.0f;
        scales_s[s] = sc;
        g_sum += sg_sum[s] * sc;
    }
    if (tid == 0u) {
        out_p[0] = g_max;
        out_p[1] = g_sum;
    }
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; s++) acc += sg_out[s * 256u + d] * scales_s[s];
        out_p[2u + d] = acc;
    }
}

kernel void glimmer_attn_combine_f32(
    device float *out [[buffer(0)]],
    device const float *parts [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    constant glimmer_attn_sk_params_t &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.T) return;

    ulong base_idx = (ulong(t) * p.n_heads + h) * p.n_splits * p.part_stride;
    device const float *bp = parts + base_idx;

    float g_max = -1e30f;
    bool any_s = false;
    for (uint s = 0u; s < p.n_splits; s++) {
        float sm = bp[ulong(s) * p.part_stride + 1u];
        if (sm > 0.0f) {
            float mx = bp[ulong(s) * p.part_stride];
            g_max = any_s ? max(g_max, mx) : mx;
            any_s = true;
        }
    }
    float g_sum = 0.0f;
    float scs[16];
    for (uint s = 0u; s < p.n_splits; s++) {
        float sm = bp[ulong(s) * p.part_stride + 1u];
        float sc = (sm > 0.0f) ? exp(bp[ulong(s) * p.part_stride] - g_max) : 0.0f;
        scs[s] = sc;
        g_sum += sm * sc;
    }
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    device float *out_ptr = out + (ulong(t) * p.n_heads + h) * p.head_dim;
    device const float *g_ptr = gate + (ulong(t) * p.n_heads + h) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_splits; s++) {
            if (scs[s] > 0.0f) acc += bp[ulong(s) * p.part_stride + 2u + d] * scs[s];
        }
        float val = acc * inv_sum;
        float gv = g_ptr[d];
        val *= 1.0f / (1.0f + exp(-gv));
        out_ptr[d] = val;
    }
}

kernel void glimmer_attn_gate_f32(
    device float *out [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const uchar *kv_cache [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    constant glimmer_attn_params_t &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.T) return;

    uint gqa_ratio = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa_ratio;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint q_pos = p.start_pos + t;
    uint k_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                       ? (q_pos + 1u - p.sliding_window)
                       : 0u;
    float score_scale = rsqrt(float(p.head_dim));

    device const float *q_ptr = Q + (ulong(t) * p.n_heads + h) * p.head_dim;

    /* Cache Q in registers per lane (up to 4 elements per lane for head_dim <= 128, or 8 up to 256) */
    float q_reg[8];
    uint n_reg = (p.head_dim + 31u) >> 5;
    if (n_reg > 8u) n_reg = 8u;
    for (uint r = 0u; r < n_reg; r++) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
    }

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool has_val = false;
    float row_max = -1e30f;
    float row_sum = 0.0f;

    device const bfloat *kv_bf = reinterpret_cast<device const bfloat *>(kv_cache);
    device const float  *kv_f32 = reinterpret_cast<device const float *>(kv_cache);

    for (uint kp = k_start + sg; kp <= q_pos; kp += 4u) {
        float dot_qk = 0.0f;
        if (p.kv_is_bf16) {
            device const bfloat *k_ptr = kv_bf + ulong(kp) * 2u * kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) {
                uint d = lane + r * 32u;
                if (d < p.head_dim) dot_qk += q_reg[r] * float(k_ptr[d]);
            }
        } else {
            device const float *k_ptr = kv_f32 + ulong(kp) * 2u * kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) {
                uint d = lane + r * 32u;
                if (d < p.head_dim) dot_qk += q_reg[r] * k_ptr[d];
            }
        }
        dot_qk = simd_sum(dot_qk) * score_scale;

        float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
        float alpha = has_val ? exp(row_max - new_max) : 0.0f;
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;
        has_val = true;

        if (p.kv_is_bf16) {
            device const bfloat *v_ptr = kv_bf + ulong(kp) * 2u * kv_dim + kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) {
                uint d = lane + r * 32u;
                if (d < p.head_dim) o_reg[r] = o_reg[r] * alpha + w * float(v_ptr[d]);
            }
        } else {
            device const float *v_ptr = kv_f32 + ulong(kp) * 2u * kv_dim + kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) {
                uint d = lane + r * 32u;
                if (d < p.head_dim) o_reg[r] = o_reg[r] * alpha + w * v_ptr[d];
            }
        }
    }

    threadgroup float sg_max[4];
    threadgroup float sg_sum[4];
    threadgroup float sg_out[4 * 256];

    if (lane == 0u) {
        sg_max[sg] = has_val ? row_max : -1e30f;
        sg_sum[sg] = has_val ? row_sum : 0.0f;
    }
    for (uint r = 0u; r < n_reg; r++) {
        uint d = lane + r * 32u;
        if (d < p.head_dim) sg_out[sg * 256u + d] = o_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -1e30f;
    bool any_sg = false;
    for (uint s = 0u; s < 4u; s++) {
        if (sg_sum[s] > 0.0f) {
            g_max = any_sg ? max(g_max, sg_max[s]) : sg_max[s];
            any_sg = true;
        }
    }

    float g_sum = 0.0f;
    float scales_s[4];
    for (uint s = 0u; s < 4u; s++) {
        float sc = (sg_sum[s] > 0.0f) ? exp(sg_max[s] - g_max) : 0.0f;
        scales_s[s] = sc;
        g_sum += sg_sum[s] * sc;
    }

    device float *out_ptr = out + (ulong(t) * p.n_heads + h) * p.head_dim;
    device const float *g_ptr = gate + (ulong(t) * p.n_heads + h) * p.head_dim;
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; s++) {
            acc += sg_out[s * 256u + d] * scales_s[s];
        }
        float val = acc * inv_sum;
        if (p.has_gate) {
            float gv = g_ptr[d];
            float sig = 1.0f / (1.0f + exp(-gv));
            val *= sig;
        }
        out_ptr[d] = val;
    }
}

/* ============================================================================
 * Elementwise SwiGLU, Vec Add, Logit Softcap, Argmax
 * ============================================================================ */

kernel void glimmer_swiglu_f32(
    device float *out [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const float *up [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    float g = gate[gid];
    float silu = g / (1.0f + exp(-g));
    out[gid] = silu * up[gid];
}

kernel void glimmer_vec_add_f32(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    dst[gid] += src[gid];
}

kernel void glimmer_softcap_f32(
    device float *logits [[buffer(0)]],
    constant glimmer_softcap_params_t &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float v = logits[gid] * p.output_multiplier;
    if (p.softcap > 0.0f) {
        v = p.softcap * precise::tanh(v / p.softcap);
    }
    logits[gid] = v;
}

kernel void glimmer_argmax_stage1_f32(
    device float *part_v [[buffer(0)]],
    device int *part_i [[buffer(1)]],
    device const float *logits [[buffer(2)]],
    constant glimmer_argmax_s_params_t &p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgpig.x;
    uint row = tgpig.y;
    device const float *lp = logits + ulong(row) * p.vocab;
    uint idx4 = blk * 1024u + tid * 4u;
    float bv = -3.4028234e38f;
    int bi = 0;
    if (idx4 + 4u <= p.vocab) {
        float4 v = *(device const float4 *)(lp + idx4);
        if (v.x > bv) { bv = v.x; bi = int(idx4); }
        if (v.y > bv) { bv = v.y; bi = int(idx4 + 1u); }
        if (v.z > bv) { bv = v.z; bi = int(idx4 + 2u); }
        if (v.w > bv) { bv = v.w; bi = int(idx4 + 3u); }
    } else {
        for (uint k = 0u; k < 4u; k++) {
            uint idx = idx4 + k;
            if (idx < p.vocab) {
                float v = lp[idx];
                if (v > bv) { bv = v; bi = int(idx); }
            }
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0]; int fi = si[0];
        for (uint s = 1u; s < 8u; s++) {
            if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
        }
        part_v[ulong(row) * 256u + blk] = fv;
        part_i[ulong(row) * 256u + blk] = fi;
    }
}

kernel void glimmer_argmax_stage2_f32(
    device int *out_ids [[buffer(0)]],
    device const float *part_v [[buffer(1)]],
    device const int *part_i [[buffer(2)]],
    constant glimmer_argmax_s_params_t &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    device const float *pv = part_v + ulong(row) * 256u;
    device const int *pi = part_i + ulong(row) * 256u;
    float bv = (tid < p.n_blk) ? pv[tid] : -3.4028234e38f;
    int bi = (tid < p.n_blk) ? pi[tid] : 0;
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0]; int fi = si[0];
        for (uint s = 1u; s < 8u; s++) {
            if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
        }
        out_ids[row] = fi;
    }
}

kernel void glimmer_argmax_f32(
    device int *out_ids [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    constant glimmer_topk_params_t &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    device const float *row_p = logits + ulong(row) * p.vocab;

    float best_v = -3.4028234e38f;
    int best_i = 0;
    for (uint i = tid; i < p.vocab; i += 256u) {
        float v = row_p[i];
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }

    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) {
        sv[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gv = sv[0];
        int gi = si[0];
        for (uint s = 1u; s < 8u; s++) {
            if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) {
                gv = sv[s];
                gi = si[s];
            }
        }
        out_ids[row] = gi;
    }
}

/* ============================================================================
 * DFlash-2 Draft Kernels
 * ============================================================================ */

kernel void glimmer_draft_conv_f32(
    device float *out [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device const float *dynamic_w [[buffer(2)]],
    device const uchar *base_kernel [[buffer(3)]],
    device const float *residual [[buffer(4)]],
    constant glimmer_draft_conv_params_t &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.rows * p.hidden;
    if (gid >= total) return;

    uint row = gid / p.hidden;
    uint ch = gid % p.hidden;
    uint conv_groups = p.hidden / p.conv_group_size;
    uint cg = ch / p.conv_group_size;
    uint dyn_stride = 4u * conv_groups;
    uint kind = p.finish ? 1u : 0u;

    float b0 = read_scalar(base_kernel, ulong(kind * 2u + 0u) * p.hidden + ch, p.w_dtype);
    float b1 = read_scalar(base_kernel, ulong(kind * 2u + 1u) * p.hidden + ch, p.w_dtype);
    float d0 = dynamic_w[ulong(row) * dyn_stride + (kind * 2u + 0u) * conv_groups + cg];
    float d1 = dynamic_w[ulong(row) * dyn_stride + (kind * 2u + 1u) * conv_groups + cg];

    float val = input[gid] * (b0 + d0);
    if (row > 0u) {
        val += input[ulong(row - 1u) * p.hidden + ch] * (b1 + d1);
    }
    if (p.finish) {
        val += residual[gid];
    }
    out[gid] = val;
}

kernel void glimmer_draft_context_kv_store_f32(
    device bfloat *draft_kv [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    constant glimmer_kv_store_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    /* Layout: [pos][n_layers][2][n_kv_heads * head_dim] */
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (t >= p.T || idx >= kv_dim) return;

    uint pos = p.start_pos + t;
    if (pos >= p.max_ctx) return;

    ulong pos_stride = ulong(p.n_layers) * 2u * kv_dim;
    device bfloat *dst = draft_kv + ulong(pos) * pos_stride + ulong(p.layer_idx) * 2u * kv_dim;
    dst[idx] = bfloat(K[ulong(t) * kv_dim + idx]);
    dst[kv_dim + idx] = bfloat(V[ulong(t) * kv_dim + idx]);
}

kernel void glimmer_draft_attn_f32(
    device float *out [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const bfloat *draft_kv [[buffer(2)]],
    device const float *blk_K [[buffer(3)]],
    device const float *blk_V [[buffer(4)]],
    constant glimmer_draft_attn_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x;
    uint r = tg_id.y;
    if (h >= p.n_heads || r >= p.rows) return;

    uint gqa_ratio = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa_ratio;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    ulong pos_stride = ulong(p.n_layers) * 2u * kv_dim;
    float score_scale = rsqrt(float(p.head_dim));

    uint q_pos = p.ctx_len + r;
    uint ctx_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
                         ? (q_pos + 1u - p.sliding_window)
                         : 0u;

    device const float *q_ptr = Q + (ulong(r) * p.n_heads + h) * p.head_dim;
    float q_reg[8];
    uint n_reg = (p.head_dim + 31u) >> 5;
    if (n_reg > 8u) n_reg = 8u;
    for (uint i = 0u; i < n_reg; i++) {
        uint d = lane + i * 32u;
        q_reg[i] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
    }

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool has_val = false;
    float row_max = -1e30f;
    float row_sum = 0.0f;

    /* 1. Cached context keys [ctx_start .. ctx_len - 1] */
    for (uint kp = ctx_start + sg; kp < p.ctx_len; kp += 4u) {
        device const bfloat *slot = draft_kv + ulong(kp) * pos_stride + ulong(p.layer_idx) * 2u * kv_dim;
        device const bfloat *k_ptr = slot + kvh * p.head_dim;
        device const bfloat *v_ptr = slot + kv_dim + kvh * p.head_dim;

        float dot_qk = 0.0f;
        for (uint i = 0u; i < n_reg; i++) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) dot_qk += q_reg[i] * float(k_ptr[d]);
        }
        dot_qk = simd_sum(dot_qk) * score_scale;

        float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
        float alpha = has_val ? exp(row_max - new_max) : 0.0f;
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;
        has_val = true;

        for (uint i = 0u; i < n_reg; i++) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) o_reg[i] = o_reg[i] * alpha + w * float(v_ptr[d]);
        }
    }

    /* 2. Current block keys [0 .. blk_end - 1] (non-causal sees all p.rows) */
    uint blk_end = p.is_causal ? (r + 1u) : p.rows;
    for (uint br = sg; br < blk_end; br += 4u) {
        device const float *k_ptr = blk_K + (ulong(br) * p.n_kv_heads + kvh) * p.head_dim;
        device const float *v_ptr = blk_V + (ulong(br) * p.n_kv_heads + kvh) * p.head_dim;

        float dot_qk = 0.0f;
        for (uint i = 0u; i < n_reg; i++) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) dot_qk += q_reg[i] * k_ptr[d];
        }
        dot_qk = simd_sum(dot_qk) * score_scale;

        float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
        float alpha = has_val ? exp(row_max - new_max) : 0.0f;
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;
        has_val = true;

        for (uint i = 0u; i < n_reg; i++) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) o_reg[i] = o_reg[i] * alpha + w * v_ptr[d];
        }
    }

    threadgroup float sg_max[4];
    threadgroup float sg_sum[4];
    threadgroup float sg_out[4 * 256];

    if (lane == 0u) {
        sg_max[sg] = has_val ? row_max : -1e30f;
        sg_sum[sg] = has_val ? row_sum : 0.0f;
    }
    for (uint i = 0u; i < n_reg; i++) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) sg_out[sg * 256u + d] = o_reg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -1e30f;
    bool any_sg = false;
    for (uint s = 0u; s < 4u; s++) {
        if (sg_sum[s] > 0.0f) {
            g_max = any_sg ? max(g_max, sg_max[s]) : sg_max[s];
            any_sg = true;
        }
    }

    float g_sum = 0.0f;
    float scales_s[4];
    for (uint s = 0u; s < 4u; s++) {
        float sc = (sg_sum[s] > 0.0f) ? exp(sg_max[s] - g_max) : 0.0f;
        scales_s[s] = sc;
        g_sum += sg_sum[s] * sc;
    }

    device float *out_ptr = out + (ulong(r) * p.n_heads + h) * p.head_dim;
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; s++) {
            acc += sg_out[s * 256u + d] * scales_s[s];
        }
        out_ptr[d] = acc * inv_sum;
    }
}

/* 2-stage parallel exact Top-16 per row for DFlash-2 candidate_selector */
kernel void glimmer_draft_topk16_stage1_f32(
    device int *part_ids [[buffer(0)]],
    device float *part_vals [[buffer(1)]],
    device const float *logits [[buffer(2)]],
    constant glimmer_topk_params_t &p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk = tgpig.x;
    uint row = tgpig.y;
    if (row >= p.rows || blk >= 32u) return;
    uint chunk = (p.vocab + 31u) >> 5u;
    uint start = blk * chunk;
    uint end = min(start + chunk, p.vocab);
    device const float *row_p = logits + ulong(row) * p.vocab;

    float lv[4] = {-3.4028234e38f, -3.4028234e38f, -3.4028234e38f, -3.4028234e38f};
    int   li[4] = {-1, -1, -1, -1};

    for (uint i = start + tid; i < end; i += 256u) {
        float v = row_p[i];
        if (v > lv[3]) {
            lv[3] = v; li[3] = int(i);
            for (int j = 3; j > 0; j--) {
                if (lv[j] > lv[j - 1] || (lv[j] == lv[j - 1] && li[j] < li[j - 1])) {
                    float tv = lv[j - 1]; lv[j - 1] = lv[j]; lv[j] = tv;
                    int ti = li[j - 1];   li[j - 1] = li[j]; li[j] = ti;
                } else break;
            }
        }
    }

    threadgroup float sv[8];
    threadgroup int   si[8];
    threadgroup int   chosen_ids[16];
    threadgroup uint  need_refill;

    ulong out_base = (ulong(row) * 32u + blk) * 16u;
    uint popped = 0u;
    for (uint rank = 0u; rank < 16u; rank++) {
        if (tid == 0u) need_refill = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (popped >= 4u) need_refill = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_refill && popped >= 4u) {
            lv[0] = lv[1] = lv[2] = lv[3] = -3.4028234e38f;
            li[0] = li[1] = li[2] = li[3] = -1;
            for (uint i = start + tid; i < end; i += 256u) {
                bool taken = false;
                for (uint r = 0u; r < rank; r++) {
                    if (int(i) == chosen_ids[r]) { taken = true; break; }
                }
                if (taken) continue;
                float v = row_p[i];
                if (v > lv[3]) {
                    lv[3] = v; li[3] = int(i);
                    for (int j = 3; j > 0; j--) {
                        if (lv[j] > lv[j - 1] || (lv[j] == lv[j - 1] && li[j] < li[j - 1])) {
                            float tv = lv[j - 1]; lv[j - 1] = lv[j]; lv[j] = tv;
                            int ti = li[j - 1];   li[j - 1] = li[j]; li[j] = ti;
                        } else break;
                    }
                }
            }
            popped = 0u;
        }

        float bv = lv[0];
        int bi = li[0];
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(bv, off);
            int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sv[0];
            int gi = si[0];
            for (uint s = 1u; s < 8u; s++) {
                if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) { gv = sv[s]; gi = si[s]; }
            }
            chosen_ids[rank] = gi;
            sv[0] = gv; si[0] = gi;
            part_ids[out_base + rank] = gi;
            part_vals[out_base + rank] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (li[0] == si[0] && li[0] >= 0) {
            lv[0] = lv[1]; li[0] = li[1];
            lv[1] = lv[2]; li[1] = li[2];
            lv[2] = lv[3]; li[2] = li[3];
            lv[3] = -3.4028234e38f; li[3] = -1;
            popped++;
        }
    }
}

kernel void glimmer_draft_topk16_stage2_f32(
    device int *out_ids [[buffer(0)]],
    device float *out_vals [[buffer(1)]],
    device const int *part_ids [[buffer(2)]],
    device const float *part_vals [[buffer(3)]],
    constant glimmer_topk_params_t &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    ulong base = ulong(row) * 512u;
    float v0 = part_vals[base + tid];
    int   i0 = part_ids[base + tid];
    float v1 = part_vals[base + 256u + tid];
    int   i1 = part_ids[base + 256u + tid];
    if (v1 > v0 || (v1 == v0 && i1 < i0)) {
        float tv = v0; v0 = v1; v1 = tv;
        int ti = i0; i0 = i1; i1 = ti;
    }

    threadgroup float sv[8];
    threadgroup int   si[8];

    for (uint rank = 0u; rank < 16u; rank++) {
        float bv = v0;
        int bi = i0;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(bv, off);
            int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sv[0];
            int gi = si[0];
            for (uint s = 1u; s < 8u; s++) {
                if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) { gv = sv[s]; gi = si[s]; }
            }
            sv[0] = gv; si[0] = gi;
            out_ids[ulong(row) * 16u + rank] = gi;
            out_vals[ulong(row) * 16u + rank] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (i0 == si[0] && i0 >= 0) {
            v0 = v1; i0 = i1;
            v1 = -3.4028234e38f; i1 = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Exact Top-16 per row for DFlash-2 candidate_selector (1 TG = 256 threads per row) */
kernel void glimmer_draft_topk16_f32(
    device int *out_ids [[buffer(0)]],
    device float *out_vals [[buffer(1)]],
    device const float *logits [[buffer(2)]],
    constant glimmer_topk_params_t &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    device const float *row_p = logits + ulong(row) * p.vocab;

    float lv[4] = {-3.4028234e38f, -3.4028234e38f, -3.4028234e38f, -3.4028234e38f};
    int   li[4] = {-1, -1, -1, -1};

    for (uint i = tid; i < p.vocab; i += 256u) {
        float v = row_p[i];
        if (v > lv[3]) {
            lv[3] = v;
            li[3] = int(i);
            for (int j = 3; j > 0; j--) {
                if (lv[j] > lv[j - 1] || (lv[j] == lv[j - 1] && li[j] < li[j - 1])) {
                    float tv = lv[j - 1]; lv[j - 1] = lv[j]; lv[j] = tv;
                    int ti = li[j - 1];   li[j - 1] = li[j]; li[j] = ti;
                } else {
                    break;
                }
            }
        }
    }

    threadgroup float sv[8];
    threadgroup int   si[8];
    threadgroup int   chosen_ids[16];
    threadgroup uint  need_refill;

    uint popped = 0u;
    for (uint rank = 0u; rank < 16u; rank++) {
        if (tid == 0u) need_refill = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (popped >= 4u) need_refill = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_refill && popped >= 4u) {
            lv[0] = lv[1] = lv[2] = lv[3] = -3.4028234e38f;
            li[0] = li[1] = li[2] = li[3] = -1;
            for (uint i = tid; i < p.vocab; i += 256u) {
                bool taken = false;
                for (uint r = 0u; r < rank; r++) {
                    if (int(i) == chosen_ids[r]) { taken = true; break; }
                }
                if (taken) continue;
                float v = row_p[i];
                if (v > lv[3]) {
                    lv[3] = v; li[3] = int(i);
                    for (int j = 3; j > 0; j--) {
                        if (lv[j] > lv[j - 1] || (lv[j] == lv[j - 1] && li[j] < li[j - 1])) {
                            float tv = lv[j - 1]; lv[j - 1] = lv[j]; lv[j] = tv;
                            int ti = li[j - 1];   li[j - 1] = li[j]; li[j] = ti;
                        } else break;
                    }
                }
            }
            popped = 0u;
        }

        float bv = lv[0];
        int bi = li[0];
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(bv, off);
            int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sv[0];
            int gi = si[0];
            for (uint s = 1u; s < 8u; s++) {
                if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) { gv = sv[s]; gi = si[s]; }
            }
            chosen_ids[rank] = gi;
            sv[0] = gv;
            si[0] = gi;
            out_ids[ulong(row) * 16u + rank] = gi;
            out_vals[ulong(row) * 16u + rank] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (li[0] == si[0] && li[0] >= 0) {
            lv[0] = lv[1]; li[0] = li[1];
            lv[1] = lv[2]; li[1] = li[2];
            lv[2] = lv[3]; li[2] = li[3];
            lv[3] = -3.4028234e38f; li[3] = -1;
            popped++;
        }
    }
}

kernel void glimmer_capture_h_f32(
    device float *captured [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant glimmer_capture_params_t &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint t = gid.y;
    if (t >= p.T || col >= p.hidden) return;
    ulong dst_idx = (ulong(t) * p.n_target_layers + p.slot) * p.hidden + col;
    captured[dst_idx] = src[ulong(t) * p.hidden + col];
}

/* Greedy chain selection over candidate_selector codebooks (1 TG = 256 threads) */
kernel void glimmer_draft_select_chain_f32(
    device int *out_tokens [[buffer(0)]],
    device const int *cand_ids [[buffer(1)]],
    device const float *cand_vals [[buffer(2)]],
    device const float *sel_hidden [[buffer(3)]],
    device const uchar *pred_cb [[buffer(4)]],
    device const uchar *succ_cb [[buffer(5)]],
    constant glimmer_selector_params_t &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float ctx_vec[256];
    threadgroup float cand_scores[16];
    threadgroup int pred_tok;

    if (tid == 0u) pred_tok = p.anchor;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < p.rows; r++) {
        uint safe_pred = (pred_tok >= 0 && uint(pred_tok) < p.vocab) ? uint(pred_tok) : 0u;
        if (tid < p.rank) {
            float pv = as_type<float>(uint(ld_u16_unaligned(pred_cb + (ulong(safe_pred) * p.rank + tid) * 2u)) << 16u);
            float hv = sel_hidden[ulong(r) * p.rank + tid];
            ctx_vec[tid] = pv * hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c_base = sg; c_base < 16u; c_base += 8u) {
            int cid = cand_ids[ulong(r) * 16u + c_base];
            uint safe_c = (cid >= 0 && uint(cid) < p.vocab) ? uint(cid) : 0u;
            float dot_s = 0.0f;
            for (uint d = lane; d < p.rank; d += 32u) {
                float sv = as_type<float>(uint(ld_u16_unaligned(succ_cb + (ulong(safe_c) * p.rank + d) * 2u)) << 16u);
                dot_s += ctx_vec[d] * sv;
            }
            dot_s = simd_sum(dot_s);
            if (lane == 0u) {
                cand_scores[c_base] = cand_vals[ulong(r) * 16u + c_base] + dot_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s = cand_scores[0];
            int best_id = cand_ids[ulong(r) * 16u + 0u];
            for (uint c = 1u; c < 16u; c++) {
                if (cand_scores[c] > best_s) {
                    best_s = cand_scores[c];
                    best_id = cand_ids[ulong(r) * 16u + c];
                }
            }
            out_tokens[r] = best_id;
            pred_tok = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * FP16-Activation Helpers & High-Throughput Decode / Prefill Kernels
 * ============================================================================ */

inline void gl_rd_bf16_2_fc(device const uchar *p, ulong idx, thread half &h0, thread half &h1)
{
    if (FC_ALIGNED_BF16_S) {
        device const ushort *sp = (device const ushort *)(p + (idx << 1));
        h0 = half(as_type<float>(uint(sp[0]) << 16u));
        h1 = half(as_type<float>(uint(sp[1]) << 16u));
    } else {
        packed_uchar4 b = *(device const packed_uchar4 *)(p + (idx << 1));
        h0 = half(as_type<float>((uint(b[0]) | (uint(b[1]) << 8u)) << 16u));
        h1 = half(as_type<float>((uint(b[2]) | (uint(b[3]) << 8u)) << 16u));
    }
}

inline uint4 gl_ld_u32x4_fc(device const uint *W, ulong idx, uint w_shift)
{
    if (FC_ALIGNED_W || w_shift == 0u) return uint4(W[idx], W[idx + 1u], W[idx + 2u], W[idx + 3u]);
    uint rsh = 32u - w_shift;
    uint u0 = W[idx], u1 = W[idx + 1u], u2 = W[idx + 2u], u3 = W[idx + 3u], u4 = W[idx + 4u];
    return uint4((u0 >> w_shift) | (u1 << rsh),
                 (u1 >> w_shift) | (u2 << rsh),
                 (u2 >> w_shift) | (u3 << rsh),
                 (u3 >> w_shift) | (u4 << rsh));
}

inline half4 gl_deq_magic_lo(uint q, half d, half mn)
{
    ushort4 u = ushort4(q & 0x000Fu, q & 0x00F0u, (q >> 8u) & 0x000Fu, (q >> 8u) & 0x00F0u);
    half4 h = as_type<half4>(u | ushort4(0x6400u, 0x5400u, 0x6400u, 0x5400u)) - half4(1024.0h, 64.0h, 1024.0h, 64.0h);
    return fma(h, d, mn);
}

inline half4 gl_deq_magic_hi(uint q, half d, half mn)
{
    uint qh = q >> 16u;
    ushort4 u = ushort4(qh & 0x000Fu, qh & 0x00F0u, (qh >> 8u) & 0x000Fu, (qh >> 8u) & 0x00F0u);
    half4 h = as_type<half4>(u | ushort4(0x6400u, 0x5400u, 0x6400u, 0x5400u)) - half4(1024.0h, 64.0h, 1024.0h, 64.0h);
    return fma(h, d, mn);
}

inline void gl_mma8_magic(
    uint2 qu, half d, half b, thread const simdgroup_half8x8 Xm[8], thread simdgroup_float8x8 &mc)
{
    half4 q0 = gl_deq_magic_lo(qu.x, d, b);
    half4 q1 = gl_deq_magic_hi(qu.x, d, b);
    half4 q2 = gl_deq_magic_lo(qu.y, d, b);
    half4 q3 = gl_deq_magic_hi(qu.y, d, b);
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

inline void gl_load_xm_dev_h(
    device const half *Xh, uint K, uint T, uint ko, ushort fc, thread simdgroup_half8x8 Xm[8])
{
    half4 a0 = half4(0.0h), a1 = half4(0.0h), b0 = half4(0.0h), b1 = half4(0.0h);
    if (fc < T) {
        device const half *pa = Xh + ulong(fc) * K + ko;
        a0 = *(device const half4 *)pa;
        a1 = *(device const half4 *)(pa + 8u);
    }
    if (fc + 1u < T) {
        device const half *pb = Xh + ulong(fc + 1u) * K + ko;
        b0 = *(device const half4 *)pb;
        b1 = *(device const half4 *)(pb + 8u);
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

/* T=1 Affine4 g64 Matvec reading half4* Xh4 */
kernel void glimmer_affine4_matvec_g64_u4_h(
    device float *y [[buffer(0)]],
    device const uint4 *W16 [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half4 *Xh4 [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= p.N) return;

    uint ng = p.K >> 6u;
    uint q_cols = p.K >> 5u;
    uint b_idx = lane >> 1u;
    uint hi = lane & 1u;
    uint even_lane = lane & ~1u;
    uint b_off = p.w_shift;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);
    ulong wb0 = ulong(r0) * q_cols, wb1 = ulong(r1) * q_cols;
    ulong gb0 = ulong(r0) * ng, gb1 = ulong(r1) * ng;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b0 = 0u; b0 < ng; b0 += 16u) {
        uint b = b0 + b_idx;
        bool active = (b < ng);
        uint col_q = (b0 << 1u) + lane;
        uint q_clamped = min(col_q, q_cols - 1u);

        uint4 w0 = W16[wb0 + q_clamped];
        uint4 w1 = W16[wb1 + q_clamped];
        if (!FC_ALIGNED_W) {
            bool need_next_mem = (lane == 31u || (col_q + 1u == q_cols));
            uint4 n0 = simd_shuffle_down(w0, 1u);
            uint4 n1 = simd_shuffle_down(w1, 1u);
            if (need_next_mem) {
                n0 = W16[wb0 + q_clamped + 1u];
                n1 = W16[wb1 + q_clamped + 1u];
            }
            w0 = gl_extract_u32x4(w0, n0, b_off);
            w1 = gl_extract_u32x4(w1, n1, b_off);
        }

        half s0 = (active && hi == 0u) ? gl_read_scalar_h_fc(scales, gb0 + b, p.scale_dtype) : 0.0h;
        half m0 = (active && hi == 0u) ? gl_read_scalar_h_fc(biases, gb0 + b, p.scale_dtype) : 0.0h;
        half s1 = (active && hi == 0u) ? gl_read_scalar_h_fc(scales, gb1 + b, p.scale_dtype) : 0.0h;
        half m1 = (active && hi == 0u) ? gl_read_scalar_h_fc(biases, gb1 + b, p.scale_dtype) : 0.0h;
        s0 = simd_shuffle(s0, even_lane); m0 = simd_shuffle(m0, even_lane);
        s1 = simd_shuffle(s1, even_lane); m1 = simd_shuffle(m1, even_lane);

        if (active) {
            uint xo = col_q << 3u;
            float4 x0 = float4(Xh4[xo + 0u]), x1 = float4(Xh4[xo + 1u]);
            float4 x2 = float4(Xh4[xo + 2u]), x3 = float4(Xh4[xo + 3u]);
            float4 x4 = float4(Xh4[xo + 4u]), x5 = float4(Xh4[xo + 5u]);
            float4 x6 = float4(Xh4[xo + 6u]), x7 = float4(Xh4[xo + 7u]);
            float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float d0 = gl_q4_dot32_f(w0, x0, x1, x2, x3, x4, x5, x6, x7);
            float d1 = gl_q4_dot32_f(w1, x0, x1, x2, x3, x4, x5, x6, x7);
            a0 = fma(d0, float(s0), fma(sx, float(m0), a0));
            a1 = fma(d1, float(s1), fma(sx, float(m1), a1));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.add_res) {
            y[row0] += a0;
            if (row0 + 1u < p.N) y[row0 + 1u] += a1;
        } else {
            y[row0] = a0;
            if (row0 + 1u < p.N) y[row0 + 1u] = a1;
        }
    }
}

/* T=2..8 Affine4 g64 4-way K-split (N=8/TG for high occupancy) reading L2-cached half* Xh */
kernel void glimmer_affine4_regmma_g64_ks4_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;

    for (uint g = sg * 2u; g < ng; g += 8u) {
        half d0, d1, b0, b1;
        gl_rd_bf16_2_fc(scales, gb + g, d0, d1);
        gl_rd_bf16_2_fc(biases, gb + g, b0, b1);
        uint2 qa0 = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, p.w_shift);
        uint2 qa1 = gl_ld_u32x2_fc(W, wb + (g + 1u) * 8u + cc * 2u, p.w_shift);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qa0, d0, b0, Xm, mc);
        gl_load_xm_dev_h(Xh, K, T, (g + 1u) * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qa1, d1, b1, Xm, mc);
    }

    threadgroup float red[4 * 64];
    red[sg * 64u + lane * 2u + 0u] = mc.thread_elements()[0];
    red[sg * 64u + lane * 2u + 1u] = mc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && row < N) {
        uint base = lane * 2u;
        float o0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float o1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        if (p.add_res) {
            if (fc < T) Y[ulong(fc) * N + row] += o0;
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += o1;
        } else {
            if (fc < T) Y[ulong(fc) * N + row] = o0;
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = o1;
        }
    }
}

/* T=2..8 Affine4 g64 N=16/TG 2-SG with threadgroup Xh cache (optimal for huge N like lmHead) */
kernel void glimmer_affine4_n16_2sg_sb_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[8 * 128];
    uint rx = tid >> 3u, cx = (tid & 7u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; g += 2u) {
        half d0, d1, b0, b1;
        gl_rd_bf16_2_fc(scales, gb + g, d0, d1);
        gl_rd_bf16_2_fc(biases, gb + g, b0, b1);
        uint2 qa0 = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, p.w_shift);
        uint2 qa1 = gl_ld_u32x2_fc(W, wb + (g + 1u) * 8u + cc * 2u, p.w_shift);
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 128u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < 2u; ++step) {
            uint2 qu = (step == 0u) ? qa0 : qa1;
            half d = (step == 0u) ? d0 : d1, b = (step == 0u) ? b0 : b1;
            uint ko = step * 64u + x_off_local;
            threadgroup const half *pa = sb + ulong(fc) * 128u + ko;
            threadgroup const half *pb = sb + ulong(fc + 1u) * 128u + ko;
            half4 a0 = *(threadgroup const half4 *)pa, a1 = *(threadgroup const half4 *)(pa + 8u);
            half4 b0 = *(threadgroup const half4 *)pb, b1 = *(threadgroup const half4 *)(pb + 8u);
            simdgroup_half8x8 Xm[8];
            Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
            Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
            Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
            Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
            Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
            Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
            Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
            Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
            gl_mma8_magic(qu, d, b, Xm, mc);
        }
    }
    if (row < N) {
        if (p.add_res) {
            if (fc < T)      Y[ulong(fc) * N + row]      += mc.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += mc.thread_elements()[1];
        } else {
            if (fc < T)      Y[ulong(fc) * N + row]      = mc.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = mc.thread_elements()[1];
        }
    }
}

/* T=2..8 Affine4 g64 4-way K-split fused Gate + Up + SwiGLU -> half* OutH */
kernel void glimmer_affine4_regmma_g64_ks4_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;

    simdgroup_float8x8 mg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;

    for (uint g = sg_i; g < ng; g += 4u) {
        half dgv = gl_read_scalar_h_fc(sg, gb + g, p.scale_dtype);
        half bgv = gl_read_scalar_h_fc(bg, gb + g, p.scale_dtype);
        half duv = gl_read_scalar_h_fc(su, gb + g, p.scale_dtype);
        half buv = gl_read_scalar_h_fc(bu, gb + g, p.scale_dtype);
        uint2 qgv = gl_ld_u32x2_fc(Wg, wb + g * 8u + cc * 2u, p.w_shift_g);
        uint2 quv = gl_ld_u32x2_fc(Wu, wb + g * 8u + cc * 2u, p.w_shift_u);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qgv, dgv, bgv, Xm, mg);
        gl_mma8_magic(quv, duv, buv, Xm, mu);
    }

    threadgroup float red[2 * 4 * 64];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 0u] = mg.thread_elements()[0];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 1u] = mg.thread_elements()[1];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 0u] = mu.thread_elements()[0];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 1u] = mu.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_i == 0u && row < N) {
        uint base = lane * 2u;
        float g0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float g1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        float u0 = red[256u + base] + red[256u + base + 64u] + red[256u + base + 128u] + red[256u + base + 192u];
        float u1 = red[256u + base + 1u] + red[256u + base + 65u] + red[256u + base + 129u] + red[256u + base + 193u];
        if (fc < T)      OutH[ulong(fc) * N + row]      = half((g0 / (1.0f + exp(-g0))) * u0);
        if (fc + 1u < T) OutH[ulong(fc + 1u) * N + row] = half((g1 / (1.0f + exp(-g1))) * u1);
    }
}

/* T=2..8 Affine4 g64 4-way K-split fused Pair (Q + Gate) -> float* Y0, float* Y1 */
kernel void glimmer_affine4_regmma_g64_ks4_pair_h(
    device float *Y0 [[buffer(0)]],
    device float *Y1 [[buffer(1)]],
    device const uint *W0 [[buffer(2)]],
    device const uchar *s0 [[buffer(3)]],
    device const uchar *b0 [[buffer(4)]],
    device const uint *W1 [[buffer(5)]],
    device const uchar *s1 [[buffer(6)]],
    device const uchar *b1 [[buffer(7)]],
    device const half *Xh [[buffer(8)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, ng2 = ng >> 1u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;

    simdgroup_float8x8 m0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 m1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint gp_per = ng2 >> 2u;
    uint gp0 = sg_i * gp_per, gp1 = (sg_i == 3u) ? ng2 : (gp0 + gp_per);

    for (uint gp = gp0; gp < gp1; ++gp) {
        uint g = gp * 2u;
        half d0a, d0b, b0a, b0b, d1a, d1b, b1a, b1b;
        gl_rd_bf16_2_fc(s0, gb + g, d0a, d0b); gl_rd_bf16_2_fc(b0, gb + g, b0a, b0b);
        gl_rd_bf16_2_fc(s1, gb + g, d1a, d1b); gl_rd_bf16_2_fc(b1, gb + g, b1a, b1b);
        uint2 q0a = gl_ld_u32x2_fc(W0, wb + g * 8u + cc * 2u, p.w_shift_g);
        uint2 q1a = gl_ld_u32x2_fc(W1, wb + g * 8u + cc * 2u, p.w_shift_u);
        uint2 q0b = gl_ld_u32x2_fc(W0, wb + (g + 1u) * 8u + cc * 2u, p.w_shift_g);
        uint2 q1b = gl_ld_u32x2_fc(W1, wb + (g + 1u) * 8u + cc * 2u, p.w_shift_u);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(q0a, d0a, b0a, Xm, m0);
        gl_mma8_magic(q1a, d1a, b1a, Xm, m1);
        gl_load_xm_dev_h(Xh, K, T, (g + 1u) * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(q0b, d0b, b0b, Xm, m0);
        gl_mma8_magic(q1b, d1b, b1b, Xm, m1);
    }

    threadgroup float red[2 * 4 * 64];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 0u] = m0.thread_elements()[0];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 1u] = m0.thread_elements()[1];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 0u] = m1.thread_elements()[0];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 1u] = m1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_i == 0u && row < N) {
        uint base = lane * 2u;
        float o0a = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float o0b = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        float o1a = red[256u + base] + red[256u + base + 64u] + red[256u + base + 128u] + red[256u + base + 192u];
        float o1b = red[256u + base + 1u] + red[256u + base + 65u] + red[256u + base + 129u] + red[256u + base + 193u];
        if (fc < T)      { Y0[ulong(fc) * N + row] = o0a;      Y1[ulong(fc) * N + row] = o1a; }
        if (fc + 1u < T) { Y0[ulong(fc + 1u) * N + row] = o0b; Y1[ulong(fc + 1u) * N + row] = o1b; }
    }
}

/* T=9..16 Affine4 g64 4-way K-split reading L2-cached half* Xh */
kernel void glimmer_affine4_regmma_g64_t16_ks4_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;

    for (uint g = sg * 2u; g < ng; g += 8u) {
        half d0, d1, b0, b1;
        gl_rd_bf16_2_fc(scales, gb + g, d0, d1);
        gl_rd_bf16_2_fc(biases, gb + g, b0, b1);
        uint2 qu0 = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, p.w_shift);
        uint2 qu1 = gl_ld_u32x2_fc(W, wb + (g + 1u) * 8u + cc * 2u, p.w_shift);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qu0, d0, b0, Xm, mc0);
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qu0, d0, b0, Xm, mc1);
        gl_load_xm_dev_h(Xh, K, T, (g + 1u) * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qu1, d1, b1, Xm, mc0);
        gl_load_xm_dev_h(Xh, K, T, (g + 1u) * 64u + x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qu1, d1, b1, Xm, mc1);
    }

    threadgroup float red[2 * 4 * 64];
    red[(0u * 4u + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0u * 4u + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1u * 4u + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1u * 4u + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && row < N) {
        uint idx = lane * 2u;
        float o0 = red[idx] + red[idx + 64u] + red[idx + 128u] + red[idx + 192u];
        float o1 = red[idx + 1u] + red[idx + 65u] + red[idx + 129u] + red[idx + 193u];
        float o2 = red[256u + idx] + red[256u + idx + 64u] + red[256u + idx + 128u] + red[256u + idx + 192u];
        float o3 = red[256u + idx + 1u] + red[256u + idx + 65u] + red[256u + idx + 129u] + red[256u + idx + 193u];
        if (p.add_res) {
            if (fc < T)       Y[ulong(fc) * N + row] += o0;
            if (fc + 1u < T)  Y[ulong(fc + 1u) * N + row] += o1;
            if (8u + fc < T)  Y[ulong(8u + fc) * N + row] += o2;
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] += o3;
        } else {
            if (fc < T)       Y[ulong(fc) * N + row] = o0;
            if (fc + 1u < T)  Y[ulong(fc + 1u) * N + row] = o1;
            if (8u + fc < T)  Y[ulong(8u + fc) * N + row] = o2;
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = o3;
        }
    }
}

/* T=9..16 Affine4 g64 4-way K-split fused Gate + Up + SwiGLU -> half* OutH */
kernel void glimmer_affine4_regmma_g64_t16_ks4_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;

    simdgroup_float8x8 mg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;

    for (uint g = sg_i; g < ng; g += 4u) {
        half dgv = gl_read_scalar_h_fc(sg, gb + g, p.scale_dtype);
        half bgv = gl_read_scalar_h_fc(bg, gb + g, p.scale_dtype);
        half duv = gl_read_scalar_h_fc(su, gb + g, p.scale_dtype);
        half buv = gl_read_scalar_h_fc(bu, gb + g, p.scale_dtype);
        uint2 qgv = gl_ld_u32x2_fc(Wg, wb + g * 8u + cc * 2u, p.w_shift_g);
        uint2 quv = gl_ld_u32x2_fc(Wu, wb + g * 8u + cc * 2u, p.w_shift_u);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qgv, dgv, bgv, Xm, mg0);
        gl_mma8_magic(quv, duv, buv, Xm, mu0);
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qgv, dgv, bgv, Xm, mg1);
        gl_mma8_magic(quv, duv, buv, Xm, mu1);
    }

    threadgroup float red[4 * 4 * 64];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 0u] = mg0.thread_elements()[0];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 1u] = mg0.thread_elements()[1];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 0u] = mg1.thread_elements()[0];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 1u] = mg1.thread_elements()[1];
    red[(2u * 4u + sg_i) * 64u + lane * 2u + 0u] = mu0.thread_elements()[0];
    red[(2u * 4u + sg_i) * 64u + lane * 2u + 1u] = mu0.thread_elements()[1];
    red[(3u * 4u + sg_i) * 64u + lane * 2u + 0u] = mu1.thread_elements()[0];
    red[(3u * 4u + sg_i) * 64u + lane * 2u + 1u] = mu1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_i == 0u && row < N) {
        uint idx = lane * 2u;
        float g0 = red[idx] + red[idx + 64u] + red[idx + 128u] + red[idx + 192u];
        float g1 = red[idx + 1u] + red[idx + 65u] + red[idx + 129u] + red[idx + 193u];
        float g2 = red[256u + idx] + red[256u + idx + 64u] + red[256u + idx + 128u] + red[256u + idx + 192u];
        float g3 = red[256u + idx + 1u] + red[256u + idx + 65u] + red[256u + idx + 129u] + red[256u + idx + 193u];
        float u0 = red[512u + idx] + red[512u + idx + 64u] + red[512u + idx + 128u] + red[512u + idx + 192u];
        float u1 = red[512u + idx + 1u] + red[512u + idx + 65u] + red[512u + idx + 129u] + red[512u + idx + 193u];
        float u2 = red[768u + idx] + red[768u + idx + 64u] + red[768u + idx + 128u] + red[768u + idx + 192u];
        float u3 = red[768u + idx + 1u] + red[768u + idx + 65u] + red[768u + idx + 129u] + red[768u + idx + 193u];
        if (fc < T)           OutH[ulong(fc) * N + row]           = half((g0 / (1.0f + exp(-g0))) * u0);
        if (fc + 1u < T)      OutH[ulong(fc + 1u) * N + row]      = half((g1 / (1.0f + exp(-g1))) * u1);
        if (8u + fc < T)      OutH[ulong(8u + fc) * N + row]      = half((g2 / (1.0f + exp(-g2))) * u2);
        if (8u + fc + 1u < T) OutH[ulong(8u + fc + 1u) * N + row] = half((g3 / (1.0f + exp(-g3))) * u3);
    }
}

/* Prefill GEMM 64x64 K=64 reading half* Xh with register prefetch */
kernel void glimmer_affine4_gemm_g64_k64_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint k_st = p.K_stride ? p.K_stride : K;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint ng = K >> 6u, ng_st = k_st >> 6u, pc_st = k_st >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lr_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half smem[8192];
    threadgroup half *sa = smem, *sb = sa + 4096u;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 32u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
    threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);

    ulong wb = ulong(row_g) * pc_st, gb = ulong(row_g) * ng_st;
    if (ng == 0u) return;
    {
        half d = gl_read_scalar_h_fc(scales, gb, p.scale_dtype);
        half mn = gl_read_scalar_h_fc(biases, gb, p.scale_dtype);
        uint4 qu = gl_ld_u32x4_fc(W, wb + hi_w * 4u, p.w_shift);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x0c = half4(0.0h), x0d = half4(0.0h);
        half4 x1a = half4(0.0h), x1b = half4(0.0h), x1c = half4(0.0h), x1d = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + q_x * 8u);
            x0a = xp[0]; x0b = xp[1]; x0c = xp[8]; x0d = xp[9];
        }
        if (ok1) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g1) * K + q_x * 8u);
            x1a = xp[0]; x1b = xp[1]; x1c = xp[8]; x1d = xp[9];
        }
        sa_base[0] = gl_deq_magic_lo(qu.x, d, mn); sa_base[1] = gl_deq_magic_hi(qu.x, d, mn);
        sa_base[128] = gl_deq_magic_lo(qu.y, d, mn); sa_base[129] = gl_deq_magic_hi(qu.y, d, mn);
        sa_base[256] = gl_deq_magic_lo(qu.z, d, mn); sa_base[257] = gl_deq_magic_hi(qu.z, d, mn);
        sa_base[384] = gl_deq_magic_lo(qu.w, d, mn); sa_base[385] = gl_deq_magic_hi(qu.w, d, mn);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        sb0[512] = x0c; sb0[513] = x0d; sb1[512] = x1c; sb1[513] = x1d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint g = 0u; g < ng; ++g) {
        half nd = 0.0h, nmn = 0.0h;
        uint4 nqu = uint4(0u);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x0c = half4(0.0h), x0d = half4(0.0h);
        half4 x1a = half4(0.0h), x1b = half4(0.0h), x1c = half4(0.0h), x1d = half4(0.0h);
        if (g + 1u < ng) {
            uint ng_i = g + 1u;
            nd = gl_read_scalar_h_fc(scales, gb + ng_i, p.scale_dtype);
            nmn = gl_read_scalar_h_fc(biases, gb + ng_i, p.scale_dtype);
            nqu = gl_ld_u32x4_fc(W, wb + ng_i * 8u + hi_w * 4u, p.w_shift);
            if (ok0) {
                device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + ng_i * 64u + q_x * 8u);
                x0a = xp[0]; x0b = xp[1]; x0c = xp[8]; x0d = xp[9];
            }
            if (ok1) {
                device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g1) * K + ng_i * 64u + q_x * 8u);
                x1a = xp[0]; x1b = xp[1]; x1c = xp[8]; x1d = xp[9];
            }
        }

        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 8u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, true);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
        if (g + 1u < ng) {
            half4 v0 = gl_deq_magic_lo(nqu.x, nd, nmn), v1 = gl_deq_magic_hi(nqu.x, nd, nmn);
            half4 v2 = gl_deq_magic_lo(nqu.y, nd, nmn), v3 = gl_deq_magic_hi(nqu.y, nd, nmn);
            half4 v4 = gl_deq_magic_lo(nqu.z, nd, nmn), v5 = gl_deq_magic_hi(nqu.z, nd, nmn);
            half4 v6 = gl_deq_magic_lo(nqu.w, nd, nmn), v7 = gl_deq_magic_hi(nqu.w, nd, nmn);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sa_base[0] = v0; sa_base[1] = v1; sa_base[128] = v2; sa_base[129] = v3;
            sa_base[256] = v4; sa_base[257] = v5; sa_base[384] = v6; sa_base[385] = v7;
            sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
            sb0[512] = x0c; sb0[513] = x0d; sb1[512] = x1c; sb1[513] = x1d;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.add_res == 0u && m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32u;
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint lm = idx >> 6u, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (p.add_res) Y[ulong(gm) * N + gn] += v;
                    else Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

/* Prefill GEMM 32x64 K=32 reading half* Xh (optimal for small N<=512 and M=17..32) */
kernel void glimmer_affine4_gemm_g64_m32n64_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint k_st = p.K_stride ? p.K_stride : K;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 32u;
    uint nb = K >> 5u, ng_st = k_st >> 6u, pc_st = k_st >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lr_w = r_w & 7u;
    uint r_x = tid >> 2u, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool ok = (tok_g < M);
    uint im_x = r_x >> 3u, ly_x = r_x & 7u;
    uint ib_b = q_x * 4u + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half smem[4096];
    threadgroup half *sa = smem, *sb = smem + 2048u;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb_p = (threadgroup half4 *)(sb + ib_b * 64u + ly_x * 8u);
    ulong wb = ulong(row_g) * pc_st, gb = ulong(row_g) * ng_st;

    for (uint b = 0u; b < nb; ++b) {
        ulong g = gb + (b >> 1u);
        half d = gl_read_scalar_h_fc(scales, g, p.scale_dtype);
        half mn = gl_read_scalar_h_fc(biases, g, p.scale_dtype);
        uint2 qu = gl_ld_u32x2_fc(W, wb + b * 4u + hi_w * 2u, p.w_shift);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g) * K + b * 32u + q_x * 8u);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = gl_deq_magic_lo(qu.x, d, mn); sa_base[1] = gl_deq_magic_hi(qu.x, d, mn);
        sa_base[128] = gl_deq_magic_lo(qu.y, d, mn); sa_base[129] = gl_deq_magic_hi(qu.y, d, mn);
        sb_p[0] = x0; sb_p[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 2u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, true);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 4u * 64u;
        }
    }

    if (p.add_res == 0u && m0 + 32u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 16u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (sgr * 16u + j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint lm = idx >> 6u, ln = idx & 63u;
            uint gm = m0 + lm, gn = n0 + ln;
            if (gm < M && gn < N) {
                float v = sc[idx];
                if (p.add_res) Y[ulong(gm) * N + gn] += v;
                else Y[ulong(gm) * N + gn] = v;
            }
        }
    }
}

/* Generic Affine4 / Affine8 / Dense / FQ4 fallbacks reading half* Xh */
kernel void glimmer_affine4_matvec_h(
    device float *y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;
    uint packed_cols = p.K >> 3u, n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols, g_base = ulong(row) * n_groups;
    float acc = 0.0f;
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 3u;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        device const half *xp = xh + col0;
        float4 xv0 = float4(*(device const half4 *)(xp));
        float4 xv1 = float4(*(device const half4 *)(xp + 4u));
        float4 wv0 = float4(ushort4(pk & 15u, (pk >> 4u) & 15u, (pk >> 8u) & 15u, (pk >> 12u) & 15u)) * s + b;
        float4 wv1 = float4(ushort4((pk >> 16u) & 15u, (pk >> 20u) & 15u, (pk >> 24u) & 15u, pk >> 28u)) * s + b;
        acc += dot(wv0, xv0) + dot(wv1, xv1);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_affine4_matmul_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg, t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);
    uint packed_cols = p.K >> 3u, n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols, g_base = ulong(row) * n_groups;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 3u;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        float4 wv0 = float4(ushort4(pk & 15u, (pk >> 4u) & 15u, (pk >> 8u) & 15u, (pk >> 12u) & 15u)) * s + b;
        float4 wv1 = float4(ushort4((pk >> 16u) & 15u, (pk >> 20u) & 15u, (pk >> 24u) & 15u, pk >> 28u)) * s + b;
        for (uint ti = 0u; ti < tn; ti++) {
            device const half *xp = Xh + ulong(t0 + ti) * p.K + col0;
            acc[ti] += dot(wv0, float4(*(device const half4 *)(xp))) + dot(wv1, float4(*(device const half4 *)(xp + 4u)));
        }
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

kernel void glimmer_affine8_matvec_h(
    device float *y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;
    uint packed_cols = p.K >> 2u, n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols, g_base = ulong(row) * n_groups;
    float acc = 0.0f;
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 2u;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        float4 wv = float4(ushort4(pk & 0xFFu, (pk >> 8u) & 0xFFu, (pk >> 16u) & 0xFFu, pk >> 24u)) * s + b;
        float4 xv = float4(*(device const half4 *)(xh + col0));
        acc += dot(wv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_affine8_matmul_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg, t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);
    uint packed_cols = p.K >> 2u, n_groups = p.K / p.group_size;
    ulong w_base = ulong(row) * packed_cols, g_base = ulong(row) * n_groups;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 2u;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = gl_ld_u32(W, w_base + pc, p.w_shift);
        float4 wv = float4(ushort4(pk & 0xFFu, (pk >> 8u) & 0xFFu, (pk >> 16u) & 0xFFu, pk >> 24u)) * s + b;
        for (uint ti = 0u; ti < tn; ti++) {
            float4 xv = float4(*(device const half4 *)(Xh + ulong(t0 + ti) * p.K + col0));
            acc[ti] += dot(wv, xv);
        }
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

/* Dense BF16 4-way K-split MMA kernel for DFlash-2 conv projections (23.5x faster!) */
inline void gl_bf16_mma8(uint4 u0, uint4 u1, thread const simdgroup_half8x8 Xm[8], thread simdgroup_float8x8 &mc)
{
    half4 q0 = half4(as_type<float4>(uint4((u0.x & 0xFFFFu) << 16u, u0.x & 0xFFFF0000u, (u0.y & 0xFFFFu) << 16u, u0.y & 0xFFFF0000u)));
    half4 q1 = half4(as_type<float4>(uint4((u0.z & 0xFFFFu) << 16u, u0.z & 0xFFFF0000u, (u0.w & 0xFFFFu) << 16u, u0.w & 0xFFFF0000u)));
    half4 q2 = half4(as_type<float4>(uint4((u1.x & 0xFFFFu) << 16u, u1.x & 0xFFFF0000u, (u1.y & 0xFFFFu) << 16u, u1.y & 0xFFFF0000u)));
    half4 q3 = half4(as_type<float4>(uint4((u1.z & 0xFFFFu) << 16u, u1.z & 0xFFFF0000u, (u1.w & 0xFFFFu) << 16u, u1.w & 0xFFFF0000u)));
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

kernel void glimmer_dense_regmma_ks4_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const half *Xh [[buffer(2)]],
    constant glimmer_dense_params_t &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, K32 = K >> 1u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    uint r0 = tg * 16u + fr, r1 = tg * 16u + 8u + fr;
    uint ir0 = min(r0, N - 1u), ir1 = min(r1, N - 1u);
    ulong wb0 = ulong(ir0) * K32, wb1 = ulong(ir1) * K32;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint g_per = ng >> 2u, g0 = sg * g_per, g1 = (sg == 3u) ? ng : (g0 + g_per);
    for (uint g = g0; g < g1; ++g) {
        uint ko = g * 64u;
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, ko + x_off_local, fc, Xm);
        uint wo = (ko >> 1u) + (fc >> 1u) * 8u;
        uint4 ua0 = uint4(W[wb0 + wo + 0u], W[wb0 + wo + 1u], W[wb0 + wo + 2u], W[wb0 + wo + 3u]);
        uint4 ua1 = uint4(W[wb0 + wo + 4u], W[wb0 + wo + 5u], W[wb0 + wo + 6u], W[wb0 + wo + 7u]);
        uint4 ub0 = uint4(W[wb1 + wo + 0u], W[wb1 + wo + 1u], W[wb1 + wo + 2u], W[wb1 + wo + 3u]);
        uint4 ub1 = uint4(W[wb1 + wo + 4u], W[wb1 + wo + 5u], W[wb1 + wo + 6u], W[wb1 + wo + 7u]);
        gl_bf16_mma8(ua0, ua1, Xm, mc0);
        gl_bf16_mma8(ub0, ub1, Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0u * 4u + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0u * 4u + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1u * 4u + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1u * 4u + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        uint row = tg * 16u + sg * 8u + fr, base = sg * 256u + lane * 2u;
        float o0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float o1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        if (row < N) {
            if (p.add_res) {
                if (fc < T) Y[ulong(fc) * N + row] += o0;
                if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += o1;
            } else {
                if (fc < T) Y[ulong(fc) * N + row] = o0;
                if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = o1;
            }
        }
    }
}

kernel void glimmer_dense_matvec_h(
    device float *y [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const half *xh [[buffer(2)]],
    constant glimmer_dense_params_t &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;
    ulong row_base = ulong(row) * p.K;
    float acc = 0.0f;
    for (uint col = lane; col < p.K; col += 32u) acc += read_scalar(W, row_base + col, p.dtype) * float(xh[col]);
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_dense_matmul_h(
    device float *Y [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const half *Xh [[buffer(2)]],
    constant glimmer_dense_params_t &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg, t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);
    ulong row_base = ulong(row) * p.K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = lane; col < p.K; col += 32u) {
        float w = read_scalar(W, row_base + col, p.dtype);
        for (uint ti = 0u; ti < tn; ti++) acc[ti] += w * float(Xh[ulong(t0 + ti) * p.K + col]);
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

/* FQ4 K-split4 (N=8/TG for high occupancy) & GEMM K64 kernels reading half* Xh */
kernel void glimmer_fq4_regmma_ks4_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * n_groups;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    for (uint g = sg; g < ng; g += 4u) {
        ulong woff = g * 8u + cc * 2u;
        uint gi = g / gs_chunks;
        uint2 qu = gl_ld_u32x2_fc(W, wb + woff, p.w_shift);
        half d = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)scales)[gb + gi])
                                   : as_type<half>(ld_u16_unaligned(scales + (gb + gi) * 2u));
        half b = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)offsets)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(offsets + (gb + gi) * 2u))) * d;
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc);
    }
    threadgroup float red[4 * 64];
    red[sg * 64u + lane * 2u + 0u] = mc.thread_elements()[0];
    red[sg * 64u + lane * 2u + 1u] = mc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && row < N) {
        uint base = lane * 2u;
        float o0 = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float o1 = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        if (p.add_res) {
            if (fc < T) Y[ulong(fc) * N + row] += o0;
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += o1;
        } else {
            if (fc < T) Y[ulong(fc) * N + row] = o0;
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = o1;
        }
    }
}

kernel void glimmer_fq4_regmma_ks4_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *og [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *ou [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * n_groups;
    simdgroup_float8x8 mg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    for (uint g = sg_i; g < ng; g += 4u) {
        ulong woff = g * 8u + cc * 2u;
        uint gi = g / gs_chunks;
        uint2 qg = gl_ld_u32x2_fc(Wg, wb + woff, p.w_shift_g);
        uint2 qu = gl_ld_u32x2_fc(Wu, wb + woff, p.w_shift_u);
        half dg = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)sg)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(sg + (gb + gi) * 2u));
        half bg = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)og)[gb + gi])
                                     : as_type<half>(ld_u16_unaligned(og + (gb + gi) * 2u))) * dg;
        half du = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)su)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(su + (gb + gi) * 2u));
        half bu = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)ou)[gb + gi])
                                     : as_type<half>(ld_u16_unaligned(ou + (gb + gi) * 2u))) * du;
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qg, dg, bg, Xm, mg);
        gl_mma8_magic(qu, du, bu, Xm, mu);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 0u] = mg.thread_elements()[0];
    red[(0u * 4u + sg_i) * 64u + lane * 2u + 1u] = mg.thread_elements()[1];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 0u] = mu.thread_elements()[0];
    red[(1u * 4u + sg_i) * 64u + lane * 2u + 1u] = mu.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_i == 0u && row < N) {
        uint base = lane * 2u;
        float g0v = red[base] + red[base + 64u] + red[base + 128u] + red[base + 192u];
        float g1v = red[base + 1u] + red[base + 65u] + red[base + 129u] + red[base + 193u];
        float u0v = red[256u + base] + red[256u + base + 64u] + red[256u + base + 128u] + red[256u + base + 192u];
        float u1v = red[256u + base + 1u] + red[256u + base + 65u] + red[256u + base + 129u] + red[256u + base + 193u];
        if (fc < T)      OutH[ulong(fc) * N + row]      = half((g0v / (1.0f + exp(-g0v))) * u0v);
        if (fc + 1u < T) OutH[ulong(fc + 1u) * N + row] = half((g1v / (1.0f + exp(-g1v))) * u1v);
    }
}

kernel void glimmer_fq4_regmma_t16_ks4_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * n_groups;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    for (uint g = sg; g < ng; g += 4u) {
        ulong woff = g * 8u + cc * 2u;
        uint gi = g / gs_chunks;
        uint2 qu = gl_ld_u32x2_fc(W, wb + woff, p.w_shift);
        half d = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)scales)[gb + gi])
                                   : as_type<half>(ld_u16_unaligned(scales + (gb + gi) * 2u));
        half b = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)offsets)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(offsets + (gb + gi) * 2u))) * d;
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc0);
        gl_load_xm_dev_h(Xh, K, T, g * 64u + x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0u * 4u + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0u * 4u + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1u * 4u + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1u * 4u + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && row < N) {
        uint idx = lane * 2u;
        float o0 = red[idx] + red[idx + 64u] + red[idx + 128u] + red[idx + 192u];
        float o1 = red[idx + 1u] + red[idx + 65u] + red[idx + 129u] + red[idx + 193u];
        float o2 = red[256u + idx] + red[256u + idx + 64u] + red[256u + idx + 128u] + red[256u + idx + 192u];
        float o3 = red[256u + idx + 1u] + red[256u + idx + 65u] + red[256u + idx + 129u] + red[256u + idx + 193u];
        if (p.add_res) {
            if (fc < T)       Y[ulong(fc) * N + row] += o0;
            if (fc + 1u < T)  Y[ulong(fc + 1u) * N + row] += o1;
            if (8u + fc < T)  Y[ulong(8u + fc) * N + row] += o2;
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] += o3;
        } else {
            if (fc < T)       Y[ulong(fc) * N + row] = o0;
            if (fc + 1u < T)  Y[ulong(fc + 1u) * N + row] = o1;
            if (8u + fc < T)  Y[ulong(8u + fc) * N + row] = o2;
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = o3;
        }
    }
}

kernel void glimmer_fq4_gemm_k64_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lr_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half smem[8192];
    threadgroup half *sa = smem, *sb = sa + 4096u;
    threadgroup half4 *sa_base = (threadgroup half4 *)(sa + (hi_w * 32u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
    threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);

    ulong wb = ulong(row_g) * pc, gb = ulong(row_g) * n_groups;
    for (uint g = 0u; g < ng; ++g) {
        ulong gi = gb + (g / gs_chunks);
        half d = as_type<half>(ld_u16_unaligned(scales + gi * 2u));
        half mn = as_type<half>(ld_u16_unaligned(offsets + gi * 2u)) * d;
        ulong woff = wb + g * 8u + hi_w * 4u;
        uint4 qu = (p.w_shift == 0u) ? uint4(W[woff + 0u], W[woff + 1u], W[woff + 2u], W[woff + 3u]) : uint4(
            gl_ld_u32(W, woff + 0u, p.w_shift), gl_ld_u32(W, woff + 1u, p.w_shift),
            gl_ld_u32(W, woff + 2u, p.w_shift), gl_ld_u32(W, woff + 3u, p.w_shift));
        half4 v0 = gl_deq_magic_lo(qu.x, d, mn), v1 = gl_deq_magic_hi(qu.x, d, mn);
        half4 v2 = gl_deq_magic_lo(qu.y, d, mn), v3 = gl_deq_magic_hi(qu.y, d, mn);
        half4 v4 = gl_deq_magic_lo(qu.z, d, mn), v5 = gl_deq_magic_hi(qu.z, d, mn);
        half4 v6 = gl_deq_magic_lo(qu.w, d, mn), v7 = gl_deq_magic_hi(qu.w, d, mn);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x0c = half4(0.0h), x0d = half4(0.0h);
        half4 x1a = half4(0.0h), x1b = half4(0.0h), x1c = half4(0.0h), x1d = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + g * 64u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1]; x0c = xp[8]; x0d = xp[9];
        }
        if (ok1) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g1) * K + g * 64u + q_x * 8u);
            x1a = xp[0]; x1b = xp[1]; x1c = xp[8]; x1d = xp[9];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sa_base[0] = v0; sa_base[1] = v1; sa_base[128] = v2; sa_base[129] = v3;
        sa_base[256] = v4; sa_base[257] = v5; sa_base[384] = v6; sa_base[385] = v7;
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        sb0[512] = x0c; sb0[513] = x0d; sb1[512] = x1c; sb1[513] = x1d;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 8u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, true);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }

    if (p.add_res == 0u && m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32u;
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint lm = idx >> 6u, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (p.add_res) Y[ulong(gm) * N + gn] += v;
                    else Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void glimmer_fq4_matvec_h(
    device float *y [[buffer(0)]],
    device const uchar *w_packed [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const half *xh [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id * 4u + sg;
    if (row >= p.N) return;
    uint byte_cols = p.K >> 1u, n_groups = p.K / p.group_size;
    device const uchar *wp = w_packed + ulong(row) * byte_cols;
    ulong g_base = ulong(row) * n_groups;
    float acc = 0.0f;
    if ((p.group_size & 7u) == 0u && (p.K & 7u) == 0u) {
        uint gs_bytes = p.group_size >> 1u;
        for (uint g = 0u; g < n_groups; g++) {
            float s = float(as_type<half>(ld_u16_unaligned(scales + (g_base + g) * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + (g_base + g) * 2u)));
            float gacc = 0.0f, gsx = 0.0f;
            uint b0 = g * gs_bytes, bend = b0 + gs_bytes;
            for (uint bc = b0 + lane * 4u; bc < bend; bc += 128u) {
                uint col0 = bc << 1u;
                packed_uchar4 b = *(device const packed_uchar4 *)(wp + bc);
                device const half *xp = xh + col0;
                float4 x0 = float4(*(device const half4 *)(xp));
                float4 x1 = float4(*(device const half4 *)(xp + 4u));
                float4 q0 = float4(ushort4(b[0] & 0xFu, b[0] >> 4u, b[1] & 0xFu, b[1] >> 4u));
                float4 q1 = float4(ushort4(b[2] & 0xFu, b[2] >> 4u, b[3] & 0xFu, b[3] >> 4u));
                gacc += dot(q0, x0) + dot(q1, x1);
                gsx += (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
            }
            acc += (gacc + o * gsx) * s;
        }
    } else {
        for (uint bc = lane; bc < byte_cols; bc += 32u) {
            uint col0 = bc << 1u;
            ulong g = g_base + (col0 / p.group_size);
            float s = float(as_type<half>(ld_u16_unaligned(scales + g * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + g * 2u)));
            uchar b = wp[bc];
            acc += ((float(b & 0xFu) + o) * s) * float(xh[col0]) + ((float(b >> 4u) + o) * s) * float(xh[col0 + 1u]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res) y[row] += acc;
        else y[row] = acc;
    }
}

kernel void glimmer_fq4_matmul_h(
    device float *Y [[buffer(0)]],
    device const uchar *w_packed [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg_id.x * 4u + sg, t0 = tg_id.y * 8u;
    if (row >= p.N || t0 >= p.T) return;
    uint tn = min(8u, p.T - t0);
    uint byte_cols = p.K >> 1u, n_groups = p.K / p.group_size;
    device const uchar *wp = w_packed + ulong(row) * byte_cols;
    ulong g_base = ulong(row) * n_groups;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if ((p.group_size & 7u) == 0u && (p.K & 7u) == 0u) {
        uint gs_bytes = p.group_size >> 1u;
        for (uint g = 0u; g < n_groups; g++) {
            float s = float(as_type<half>(ld_u16_unaligned(scales + (g_base + g) * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + (g_base + g) * 2u)));
            float gacc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float gsx[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            uint b0 = g * gs_bytes, bend = b0 + gs_bytes;
            for (uint bc = b0 + lane * 4u; bc < bend; bc += 128u) {
                uint col0 = bc << 1u;
                packed_uchar4 b = *(device const packed_uchar4 *)(wp + bc);
                float4 q0 = float4(ushort4(b[0] & 0xFu, b[0] >> 4u, b[1] & 0xFu, b[1] >> 4u));
                float4 q1 = float4(ushort4(b[2] & 0xFu, b[2] >> 4u, b[3] & 0xFu, b[3] >> 4u));
                for (uint ti = 0u; ti < tn; ti++) {
                    device const half *xp = Xh + ulong(t0 + ti) * p.K + col0;
                    float4 x0 = float4(*(device const half4 *)(xp));
                    float4 x1 = float4(*(device const half4 *)(xp + 4u));
                    gacc[ti] += dot(q0, x0) + dot(q1, x1);
                    gsx[ti] += (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                }
            }
            for (uint ti = 0u; ti < tn; ti++) acc[ti] += (gacc[ti] + o * gsx[ti]) * s;
        }
    } else {
        for (uint bc = lane; bc < byte_cols; bc += 32u) {
            uint col0 = bc << 1u;
            ulong g = g_base + (col0 / p.group_size);
            float s = float(as_type<half>(ld_u16_unaligned(scales + g * 2u)));
            float o = float(as_type<half>(ld_u16_unaligned(offsets + g * 2u)));
            uchar b = wp[bc];
            float w0 = (float(b & 0xFu) + o) * s, w1 = (float(b >> 4u) + o) * s;
            for (uint ti = 0u; ti < tn; ti++) {
                device const half *xp = Xh + ulong(t0 + ti) * p.K + col0;
                acc[ti] += w0 * float(xp[0]) + w1 * float(xp[1]);
            }
        }
    }
    for (uint ti = 0u; ti < tn; ti++) {
        float sum = simd_sum(acc[ti]);
        if (lane == 0u) {
            ulong idx = ulong(t0 + ti) * p.N + row;
            if (p.add_res) Y[idx] += sum;
            else Y[idx] = sum;
        }
    }
}

/* FP16-output Norms, SwiGLU, FlashAttention GQA, and Draft Conv/Attn */
kernel void glimmer_rmsnorm_h(
    device half *out_h [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    constant glimmer_norm_params_t &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.T) return;
    threadgroup float smem[8];
    device const float *xr = x + ulong(row) * p.hidden;
    device half *yr = out_h + ulong(row) * p.hidden;

    float sq = 0.0f;
    for (uint c = tid; c < p.hidden; c += 256u) {
        float v = xr[c];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; i++) total += smem[i];
        smem[0] = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];

    for (uint c = tid; c < p.hidden; c += 256u) {
        float sc = 1.0f;
        if (p.mode == 1u) sc = read_scalar(w, c, p.w_dtype);
        else if (p.mode == 2u) sc = 1.0f + read_scalar(w, c, p.w_dtype);
        yr[c] = half(xr[c] * inv * sc);
    }
}

kernel void glimmer_norm_add_norm_h(
    device float *x_res [[buffer(0)]],
    device const float *y_sub [[buffer(1)]],
    device half *norm_out_h [[buffer(2)]],
    device const uchar *w1 [[buffer(3)]],
    device const uchar *w2 [[buffer(4)]],
    device half *captured_h [[buffer(5)]],
    constant glimmer_norm_add_norm_params_t &p [[buffer(6)]],
    device const half *ane_y [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.T) return;
    threadgroup float smem[8];
    device float *xr = x_res + ulong(row) * p.hidden;
    device const float *yr = y_sub + ulong(row) * p.hidden;
    device const half *ar = ane_y + ulong(row) * p.hidden;
    device half *nr = norm_out_h + ulong(row) * p.hidden;

    float sq1 = 0.0f;
    uint H4 = p.hidden >> 2u;
    if ((p.hidden & 3u) == 0u) {
        device const float4 *y4 = (device const float4 *)yr;
        device const half4 *a4 = (device const half4 *)ar;
        for (uint c4 = tid; c4 < H4; c4 += 256u) {
            float4 v = y4[c4];
            if (p.pad != 0u) v += float4(a4[c4]);
            sq1 += dot(v, v);
        }
    } else {
        for (uint c = tid; c < p.hidden; c += 256u) {
            float v = yr[c];
            if (p.pad != 0u) v += float(ar[c]);
            sq1 += v * v;
        }
    }
    sq1 = simd_sum(sq1);
    if (lane == 0u) smem[sg] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrt(tot / float(p.hidden) + p.eps1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = smem[0];

    float sq2 = 0.0f;
    ulong cap_base = (p.capture_slot >= 0) ? ((ulong(row) * p.n_target_layers + uint(p.capture_slot)) * p.hidden) : 0ULL;
    if ((p.hidden & 3u) == 0u) {
        device float4 *x4 = (device float4 *)xr;
        device const float4 *y4 = (device const float4 *)yr;
        device const half4 *a4 = (device const half4 *)ar;
        device half4 *cap4 = (device half4 *)(captured_h + cap_base);
        for (uint c4 = tid; c4 < H4; c4 += 256u) {
            uint c = c4 << 2u;
            float4 sc = float4(1.0f);
            if (p.mode1 == 1u) {
                sc = float4(read_scalar(w1, c, p.w1_dtype), read_scalar(w1, c + 1u, p.w1_dtype),
                            read_scalar(w1, c + 2u, p.w1_dtype), read_scalar(w1, c + 3u, p.w1_dtype));
            } else if (p.mode1 == 2u) {
                sc = 1.0f + float4(read_scalar(w1, c, p.w1_dtype), read_scalar(w1, c + 1u, p.w1_dtype),
                                   read_scalar(w1, c + 2u, p.w1_dtype), read_scalar(w1, c + 3u, p.w1_dtype));
            }
            float4 yv = y4[c4];
            if (p.pad != 0u) yv += float4(a4[c4]);
            float4 h = fma(yv * inv1, sc, x4[c4]);
            x4[c4] = h;
            if (p.capture_slot >= 0) cap4[c4] = half4(clamp(h, -65504.0f, 65504.0f));
            sq2 += dot(h, h);
        }
    } else {
        for (uint c = tid; c < p.hidden; c += 256u) {
            float sc = 1.0f;
            if (p.mode1 == 1u) sc = read_scalar(w1, c, p.w1_dtype);
            else if (p.mode1 == 2u) sc = 1.0f + read_scalar(w1, c, p.w1_dtype);
            float yv = yr[c];
            if (p.pad != 0u) yv += float(ar[c]);
            float h = xr[c] + yv * inv1 * sc;
            xr[c] = h;
            if (p.capture_slot >= 0) captured_h[cap_base + c] = half(clamp(h, -65504.0f, 65504.0f));
            sq2 += h * h;
        }
    }

    if (!p.has_norm2) return;
    sq2 = simd_sum(sq2);
    if (lane == 0u) smem[sg] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrt(tot / float(p.hidden) + p.eps2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = smem[0];

    if ((p.hidden & 3u) == 0u) {
        device const float4 *x4 = (device const float4 *)xr;
        device half4 *n4 = (device half4 *)nr;
        for (uint c4 = tid; c4 < H4; c4 += 256u) {
            uint c = c4 << 2u;
            float4 sc = float4(1.0f);
            if (p.mode2 == 1u) {
                sc = float4(read_scalar(w2, c, p.w2_dtype), read_scalar(w2, c + 1u, p.w2_dtype),
                            read_scalar(w2, c + 2u, p.w2_dtype), read_scalar(w2, c + 3u, p.w2_dtype));
            } else if (p.mode2 == 2u) {
                sc = 1.0f + float4(read_scalar(w2, c, p.w2_dtype), read_scalar(w2, c + 1u, p.w2_dtype),
                                   read_scalar(w2, c + 2u, p.w2_dtype), read_scalar(w2, c + 3u, p.w2_dtype));
            }
            n4[c4] = half4(x4[c4] * inv2 * sc);
        }
    } else {
        for (uint c = tid; c < p.hidden; c += 256u) {
            float sc = 1.0f;
            if (p.mode2 == 1u) sc = read_scalar(w2, c, p.w2_dtype);
            else if (p.mode2 == 2u) sc = 1.0f + read_scalar(w2, c, p.w2_dtype);
            nr[c] = half(xr[c] * inv2 * sc);
        }
    }
}

kernel void glimmer_swiglu_h(
    device half *out_h [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const float *up [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    float g = gate[gid];
    float silu = g / (1.0f + exp(-g));
    out_h[gid] = half(silu * up[gid]);
}

/* FlashAttention GQA for head_dim=128, GQA<=16 (T>16 prefill), writing half* out_h */
kernel void glimmer_fa_gqa16_d128_h(
    device half *out_h [[buffer(0)]],
    device const float4 *Q [[buffer(1)]],
    device const bfloat *kv_cache [[buffer(2)]],
    device const float4 *gate [[buffer(3)]],
    constant glimmer_attn_params_t &p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = tgpig.x, tok0 = tgpig.y * 2u;
    if (tok0 >= p.T) return;
    uint nt_q = min(2u, p.T - tok0);
    uint max_pos = p.start_pos + tok0 + nt_q - 1u;
    uint min_k = (p.sliding_window > 0u && (p.start_pos + tok0 + 1u) > p.sliding_window)
                     ? (p.start_pos + tok0 + 1u - p.sliding_window) : 0u;
    float scale = rsqrt(128.0f);
    uint kv_dim = p.n_kv_heads * 128u;

    threadgroup half sq[32 * 128];
    threadgroup half skv[32 * 128];
    {
        uint qr = tid >> 2u, qc = (tid & 3u) * 8u, qt = qr >> 4u, qh = qr & 15u, h = kvh * gqa + qh;
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq + qr * 128u + qc * 4u);
        if (qt < nt_q && qh < gqa) {
            device const float4 *qp = Q + ((ulong(tok0 + qt) * p.n_heads + h) * 128u) / 4u + qc;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(qp[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(0.0h);
        }
    }
    float row_m = -1e30f, row_l = 0.0f;
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint q_row0 = simd * 8u;
    ushort rl = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    uint my_row_idx = q_row0 + rl;
    uint my_lim = p.start_pos + tok0 + (my_row_idx >> 4u);
    uint my_min_k = (p.sliding_window > 0u && my_lim + 1u > p.sliding_window) ? (my_lim + 1u - p.sliding_window) : 0u;
    bool my_valid_row = ((my_row_idx >> 4u) < nt_q) && ((my_row_idx & 15u) < gqa);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = min_k; t0 <= max_pos; t0 += 32u) {
        uint tn = min(32u, max_pos + 1u - t0);
        {
            uint kt = tid >> 2u, kc = (tid & 3u) * 32u;
            threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 128u + kc);
            if (kt < tn) {
                if (FC_KV_INT8) {
                    uint kv_stride = (2u * kv_dim + 4u * p.n_kv_heads + 15u) & ~15u;
                    device const uchar *tok_ptr = reinterpret_cast<device const uchar *>(kv_cache) + ulong(t0 + kt) * kv_stride;
                    half sk = *(reinterpret_cast<device const half *>(tok_ptr + 2u * kv_dim) + kvh);
                    device const char4 *kp4 = reinterpret_cast<device const char4 *>(tok_ptr + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(kp4[j]) * sk;
                } else {
                    device const bfloat4 *kp4 = (device const bfloat4 *)(kv_cache + ulong(t0 + kt) * 2u * kv_dim + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(float4(kp4[j]));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) ms[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0u; dd < 128u; dd += 8u) {
            simdgroup_half8x8 qa, kb0, kb1, kb2, kb3;
            simdgroup_load(qa, &sq[q_row0 * 128u + dd], 128);
            simdgroup_load(kb0, &skv[0 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb2, &skv[16 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb3, &skv[24 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms[0], qa, kb0, ms[0]);
            simdgroup_multiply_accumulate(ms[1], qa, kb1, ms[1]);
            simdgroup_multiply_accumulate(ms[2], qa, kb2, ms[2]);
            simdgroup_multiply_accumulate(ms[3], qa, kb3, ms[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint kt = tid >> 2u, kc = (tid & 3u) * 32u;
            threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 128u + kc);
            if (kt < tn) {
                if (FC_KV_INT8) {
                    uint kv_stride = (2u * kv_dim + 4u * p.n_kv_heads + 15u) & ~15u;
                    device const uchar *tok_ptr = reinterpret_cast<device const uchar *>(kv_cache) + ulong(t0 + kt) * kv_stride;
                    half sv = *(reinterpret_cast<device const half *>(tok_ptr + 2u * kv_dim) + p.n_kv_heads + kvh);
                    device const char4 *vp4 = reinterpret_cast<device const char4 *>(tok_ptr + kv_dim + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(vp4[j]) * sv;
                } else {
                    device const bfloat4 *vp4 = (device const bfloat4 *)(kv_cache + ulong(t0 + kt) * 2u * kv_dim + kv_dim + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(float4(vp4[j]));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(0.0h);
            }
        }
        float s[8];
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint c0 = k * 8u + fc;
            s[k * 2u + 0u] = (my_valid_row && c0 < tn && t0 + c0 <= my_lim && t0 + c0 >= my_min_k) ? ms[k].thread_elements()[0] * scale : -1e30f;
            s[k * 2u + 1u] = (my_valid_row && c0 + 1u < tn && t0 + c0 + 1u <= my_lim && t0 + c0 + 1u >= my_min_k) ? ms[k].thread_elements()[1] * scale : -1e30f;
        }
        float rm = max(max(max(s[0], s[1]), max(s[2], s[3])), max(max(s[4], s[5]), max(s[6], s[7])));
        rm = max(rm, simd_shuffle_xor(rm, 1u));
        rm = max(rm, simd_shuffle_xor(rm, 8u));
        float rmax = max(row_m, rm);
        float alpha = (row_l > 0.0f) ? exp(row_m - rmax) : 0.0f;
        simdgroup_half8x8 pa[4];
        float ls = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float p0 = (s[k * 2u + 0u] > -1e20f) ? exp(s[k * 2u + 0u] - rmax) : 0.0f;
            float p1 = (s[k * 2u + 1u] > -1e20f) ? exp(s[k * 2u + 1u] - rmax) : 0.0f;
            pa[k].thread_elements()[0] = half(p0);
            pa[k].thread_elements()[1] = half(p1);
            ls += p0 + p1;
        }
        ls += simd_shuffle_xor(ls, 1u);
        ls += simd_shuffle_xor(ls, 8u);
        row_m = rmax;
        row_l = row_l * alpha + ls;
        if (t0 > min_k) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                mo[j].thread_elements()[0] *= alpha;
                mo[j].thread_elements()[1] *= alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &skv[(k * 8u) * 128u + j * 8u], 128);
                simdgroup_multiply_accumulate(mo[j], pa[k], vb, mo[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        mo[j].thread_elements()[0] *= inv_l;
        mo[j].thread_elements()[1] *= inv_l;
    }
    threadgroup float *sout = (threadgroup float *)sq;
    for (uint half_q = 0u; half_q < 2u; ++half_q) {
        if (half_q < nt_q) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((simd >> 1u) == half_q) {
                uint sg_r = (simd & 1u) * 8u;
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) simdgroup_store(mo[j], sout + sg_r * 128u + j * 8u, 128);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint qh = tid >> 3u, dc0 = (tid & 7u) * 16u;
            if (qh < gqa) {
                uint h = kvh * gqa + qh;
                for (uint c = 0u; c < 4u; ++c) {
                    uint dc = dc0 + c * 4u;
                    float4 v = *(threadgroup const float4 *)(sout + qh * 128u + dc);
                    ulong idx = (ulong(tok0 + half_q) * p.n_heads + h) * 32u + (dc >> 2u);
                    if (p.has_gate) {
                        float4 g = gate[idx];
                        v *= (1.0f / (1.0f + exp(-g)));
                    }
                    ((device half4 *)out_h)[idx] = half4(v);
                }
            }
        }
    }
}

/* Split-K FlashAttention GQA for head_dim=128, GQA<=16 (T<=16, max_kv_len>256) */
kernel void glimmer_fa_gqa16_d128_splitk(
    device float *parts [[buffer(0)]],
    device const float4 *Q [[buffer(1)]],
    device const bfloat *kv_cache [[buffer(2)]],
    constant glimmer_attn_sk_params_t &p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = tgpig.x, tok0 = tgpig.y * 2u, s_id = tgpig.z;
    if (tok0 >= p.T || s_id >= p.n_splits) return;
    uint nt_q = min(2u, p.T - tok0);
    uint max_pos = p.start_pos + tok0 + nt_q - 1u;
    uint min_k = (p.sliding_window > 0u && (p.start_pos + tok0 + 1u) > p.sliding_window)
                     ? (p.start_pos + tok0 + 1u - p.sliding_window) : 0u;
    uint total_k = max_pos + 1u - min_k;
    uint chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint sp_lo = min_k + s_id * chunk;
    uint sp_hi = min(sp_lo + chunk, max_pos + 1u);
    if (sp_lo >= sp_hi) {
        uint qh = tid >> 3u, qt = tid & 1u;
        if (qt < nt_q && qh < gqa && (tid & 7u) < 2u) {
            uint h = kvh * gqa + qh;
            ulong p_idx = ((ulong(tok0 + qt) * p.n_heads + h) * p.n_splits + s_id) * p.part_stride;
            parts[p_idx + 0u] = -1e30f;
            parts[p_idx + 1u] = 0.0f;
        }
        return;
    }

    float scale = rsqrt(128.0f);
    uint kv_dim = p.n_kv_heads * 128u;
    threadgroup half sq[32 * 128];
    threadgroup half skv[32 * 128];
    {
        uint qr = tid >> 2u, qc = (tid & 3u) * 8u, qt = qr >> 4u, qh = qr & 15u, h = kvh * gqa + qh;
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq + qr * 128u + qc * 4u);
        if (qt < nt_q && qh < gqa) {
            device const float4 *qp = Q + ((ulong(tok0 + qt) * p.n_heads + h) * 128u) / 4u + qc;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(qp[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(0.0h);
        }
    }
    float row_m = -1e30f, row_l = 0.0f;
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint q_row0 = simd * 8u;
    ushort rl = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    uint my_row_idx = q_row0 + rl;
    uint my_lim = p.start_pos + tok0 + (my_row_idx >> 4u);
    uint my_min_k = (p.sliding_window > 0u && my_lim + 1u > p.sliding_window) ? (my_lim + 1u - p.sliding_window) : 0u;
    bool my_valid_row = ((my_row_idx >> 4u) < nt_q) && ((my_row_idx & 15u) < gqa);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = sp_lo; t0 < sp_hi; t0 += 32u) {
        uint tn = min(32u, sp_hi - t0);
        {
            uint kt = tid >> 2u, kc = (tid & 3u) * 32u;
            threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 128u + kc);
            if (kt < tn) {
                if (FC_KV_INT8) {
                    uint kv_stride = (2u * kv_dim + 4u * p.n_kv_heads + 15u) & ~15u;
                    device const uchar *tok_ptr = reinterpret_cast<device const uchar *>(kv_cache) + ulong(t0 + kt) * kv_stride;
                    half sk = *(reinterpret_cast<device const half *>(tok_ptr + 2u * kv_dim) + kvh);
                    device const char4 *kp4 = reinterpret_cast<device const char4 *>(tok_ptr + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(kp4[j]) * sk;
                } else {
                    device const bfloat4 *kp4 = (device const bfloat4 *)(kv_cache + ulong(t0 + kt) * 2u * kv_dim + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(float4(kp4[j]));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) ms[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0u; dd < 128u; dd += 8u) {
            simdgroup_half8x8 qa, kb0, kb1, kb2, kb3;
            simdgroup_load(qa, &sq[q_row0 * 128u + dd], 128);
            simdgroup_load(kb0, &skv[0 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb2, &skv[16 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb3, &skv[24 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms[0], qa, kb0, ms[0]);
            simdgroup_multiply_accumulate(ms[1], qa, kb1, ms[1]);
            simdgroup_multiply_accumulate(ms[2], qa, kb2, ms[2]);
            simdgroup_multiply_accumulate(ms[3], qa, kb3, ms[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint kt = tid >> 2u, kc = (tid & 3u) * 32u;
            threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 128u + kc);
            if (kt < tn) {
                if (FC_KV_INT8) {
                    uint kv_stride = (2u * kv_dim + 4u * p.n_kv_heads + 15u) & ~15u;
                    device const uchar *tok_ptr = reinterpret_cast<device const uchar *>(kv_cache) + ulong(t0 + kt) * kv_stride;
                    half sv = *(reinterpret_cast<device const half *>(tok_ptr + 2u * kv_dim) + p.n_kv_heads + kvh);
                    device const char4 *vp4 = reinterpret_cast<device const char4 *>(tok_ptr + kv_dim + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(vp4[j]) * sv;
                } else {
                    device const bfloat4 *vp4 = (device const bfloat4 *)(kv_cache + ulong(t0 + kt) * 2u * kv_dim + kv_dim + kvh * 128u + kc);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(float4(vp4[j]));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(0.0h);
            }
        }
        float s[8];
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint c0 = k * 8u + fc;
            s[k * 2u + 0u] = (my_valid_row && c0 < tn && t0 + c0 <= my_lim && t0 + c0 >= my_min_k) ? ms[k].thread_elements()[0] * scale : -1e30f;
            s[k * 2u + 1u] = (my_valid_row && c0 + 1u < tn && t0 + c0 + 1u <= my_lim && t0 + c0 + 1u >= my_min_k) ? ms[k].thread_elements()[1] * scale : -1e30f;
        }
        float rm = max(max(max(s[0], s[1]), max(s[2], s[3])), max(max(s[4], s[5]), max(s[6], s[7])));
        rm = max(rm, simd_shuffle_xor(rm, 1u));
        rm = max(rm, simd_shuffle_xor(rm, 8u));
        float rmax = max(row_m, rm);
        float alpha = (row_l > 0.0f) ? exp(row_m - rmax) : 0.0f;
        simdgroup_half8x8 pa[4];
        float ls = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float p0 = (s[k * 2u + 0u] > -1e20f) ? exp(s[k * 2u + 0u] - rmax) : 0.0f;
            float p1 = (s[k * 2u + 1u] > -1e20f) ? exp(s[k * 2u + 1u] - rmax) : 0.0f;
            pa[k].thread_elements()[0] = half(p0);
            pa[k].thread_elements()[1] = half(p1);
            ls += p0 + p1;
        }
        ls += simd_shuffle_xor(ls, 1u);
        ls += simd_shuffle_xor(ls, 8u);
        row_m = rmax;
        row_l = row_l * alpha + ls;
        if (t0 > sp_lo) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                mo[j].thread_elements()[0] *= alpha;
                mo[j].thread_elements()[1] *= alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &skv[(k * 8u) * 128u + j * 8u], 128);
                simdgroup_multiply_accumulate(mo[j], pa[k], vb, mo[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sout = (threadgroup float *)sq;
    threadgroup float s_m[32], s_l[32];
    if ((lane & 9u) == 0u) { s_m[my_row_idx] = row_m; s_l[my_row_idx] = row_l; }
    for (uint half_q = 0u; half_q < 2u; ++half_q) {
        if (half_q < nt_q) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((simd >> 1u) == half_q) {
                uint sg_r = (simd & 1u) * 8u;
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) simdgroup_store(mo[j], sout + sg_r * 128u + j * 8u, 128);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint qh = tid >> 3u, dc0 = (tid & 7u) * 16u;
            if (qh < gqa) {
                uint h = kvh * gqa + qh;
                ulong p_idx = ((ulong(tok0 + half_q) * p.n_heads + h) * p.n_splits + s_id) * p.part_stride;
                if ((tid & 7u) == 0u) {
                    parts[p_idx + 0u] = s_m[half_q * 16u + qh];
                    parts[p_idx + 1u] = s_l[half_q * 16u + qh];
                }
                for (uint c = 0u; c < 4u; ++c) {
                    uint dc = dc0 + c * 4u;
                    *(device float4 *)(parts + p_idx + 2u + dc) = *(threadgroup const float4 *)(sout + qh * 128u + dc);
                }
            }
        }
    }
}

kernel void glimmer_attn_combine_h(
    device half *out_h [[buffer(0)]],
    device const float *parts [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    constant glimmer_attn_sk_params_t &p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tg_id.x, t = tg_id.y;
    if (h >= p.n_heads || t >= p.T) return;
    ulong base_idx = (ulong(t) * p.n_heads + h) * p.n_splits * p.part_stride;
    device const float *bp = parts + base_idx;
    float g_max = -1e30f;
    bool any_s = false;
    for (uint s = 0u; s < p.n_splits; s++) {
        float sm = bp[ulong(s) * p.part_stride + 1u];
        if (sm > 0.0f) {
            float mx = bp[ulong(s) * p.part_stride];
            g_max = any_s ? max(g_max, mx) : mx;
            any_s = true;
        }
    }
    float g_sum = 0.0f;
    float scs[16];
    for (uint s = 0u; s < p.n_splits; s++) {
        float sm = bp[ulong(s) * p.part_stride + 1u];
        float sc = (sm > 0.0f) ? exp(bp[ulong(s) * p.part_stride] - g_max) : 0.0f;
        scs[s] = sc;
        g_sum += sm * sc;
    }
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    device half *out_ptr = out_h + (ulong(t) * p.n_heads + h) * p.head_dim;
    device const float *g_ptr = gate + (ulong(t) * p.n_heads + h) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_splits; s++) {
            if (scs[s] > 0.0f) acc += bp[ulong(s) * p.part_stride + 2u + d] * scs[s];
        }
        float val = acc * inv_sum;
        float gv = g_ptr[d];
        val *= 1.0f / (1.0f + exp(-gv));
        out_ptr[d] = half(val);
    }
}

kernel void glimmer_attn_gate_h(
    device half *out_h [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const uchar *kv_cache [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    constant glimmer_attn_params_t &p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, t = tg_id.y;
    if (h >= p.n_heads || t >= p.T) return;
    uint gqa_ratio = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa_ratio;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint q_pos = p.start_pos + t;
    uint k_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window) ? (q_pos + 1u - p.sliding_window) : 0u;
    float score_scale = rsqrt(float(p.head_dim));
    device const float *q_ptr = Q + (ulong(t) * p.n_heads + h) * p.head_dim;
    float q_reg[8];
    uint n_reg = (p.head_dim + 31u) >> 5u;
    if (n_reg > 8u) n_reg = 8u;
    for (uint r = 0u; r < n_reg; r++) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
    }
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool has_val = false;
    float row_max = -1e30f, row_sum = 0.0f;
    device const bfloat *kv_bf = reinterpret_cast<device const bfloat *>(kv_cache);
    device const float *kv_f32 = reinterpret_cast<device const float *>(kv_cache);
    uint kv_stride = (2u * kv_dim + 4u * p.n_kv_heads + 15u) & ~15u;
    for (uint kp = k_start + sg; kp <= q_pos; kp += 4u) {
        float dot_qk = 0.0f;
        if (p.kv_is_bf16 == 2u) {
            device const uchar *tok_ptr = kv_cache + ulong(kp) * kv_stride;
            float sk = float(*(reinterpret_cast<device const half *>(tok_ptr + 2u * kv_dim) + kvh));
            device const char *k_ptr = reinterpret_cast<device const char *>(tok_ptr + kvh * p.head_dim);
            for (uint r = 0u; r < n_reg; r++) { uint d = lane + r * 32u; if (d < p.head_dim) dot_qk += q_reg[r] * float(k_ptr[d]); }
            dot_qk = simd_sum(dot_qk) * sk * score_scale;
        } else if (p.kv_is_bf16) {
            device const bfloat *k_ptr = kv_bf + ulong(kp) * 2u * kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) { uint d = lane + r * 32u; if (d < p.head_dim) dot_qk += q_reg[r] * float(k_ptr[d]); }
            dot_qk = simd_sum(dot_qk) * score_scale;
        } else {
            device const float *k_ptr = kv_f32 + ulong(kp) * 2u * kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) { uint d = lane + r * 32u; if (d < p.head_dim) dot_qk += q_reg[r] * k_ptr[d]; }
            dot_qk = simd_sum(dot_qk) * score_scale;
        }
        float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
        float alpha = has_val ? exp(row_max - new_max) : 0.0f;
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;
        has_val = true;
        if (p.kv_is_bf16 == 2u) {
            device const uchar *tok_ptr = kv_cache + ulong(kp) * kv_stride;
            float sv = w * float(*(reinterpret_cast<device const half *>(tok_ptr + 2u * kv_dim) + p.n_kv_heads + kvh));
            device const char *v_ptr = reinterpret_cast<device const char *>(tok_ptr + kv_dim + kvh * p.head_dim);
            for (uint r = 0u; r < n_reg; r++) { uint d = lane + r * 32u; if (d < p.head_dim) o_reg[r] = o_reg[r] * alpha + sv * float(v_ptr[d]); }
        } else if (p.kv_is_bf16) {
            device const bfloat *v_ptr = kv_bf + ulong(kp) * 2u * kv_dim + kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) { uint d = lane + r * 32u; if (d < p.head_dim) o_reg[r] = o_reg[r] * alpha + w * float(v_ptr[d]); }
        } else {
            device const float *v_ptr = kv_f32 + ulong(kp) * 2u * kv_dim + kv_dim + kvh * p.head_dim;
            for (uint r = 0u; r < n_reg; r++) { uint d = lane + r * 32u; if (d < p.head_dim) o_reg[r] = o_reg[r] * alpha + w * v_ptr[d]; }
        }
    }
    threadgroup float sg_max[4], sg_sum[4], sg_out[4 * 256];
    if (lane == 0u) { sg_max[sg] = has_val ? row_max : -1e30f; sg_sum[sg] = has_val ? row_sum : 0.0f; }
    for (uint r = 0u; r < n_reg; r++) { uint d = lane + r * 32u; if (d < p.head_dim) sg_out[sg * 256u + d] = o_reg[r]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_max = -1e30f;
    bool any_sg = false;
    for (uint s = 0u; s < 4u; s++) if (sg_sum[s] > 0.0f) { g_max = any_sg ? max(g_max, sg_max[s]) : sg_max[s]; any_sg = true; }
    float g_sum = 0.0f, scales_s[4];
    for (uint s = 0u; s < 4u; s++) { float sc = (sg_sum[s] > 0.0f) ? exp(sg_max[s] - g_max) : 0.0f; scales_s[s] = sc; g_sum += sg_sum[s] * sc; }
    device half *out_ptr = out_h + (ulong(t) * p.n_heads + h) * p.head_dim;
    device const float *g_ptr = gate + (ulong(t) * p.n_heads + h) * p.head_dim;
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; s++) acc += sg_out[s * 256u + d] * scales_s[s];
        float val = acc * inv_sum;
        if (p.has_gate) { float gv = g_ptr[d]; val *= 1.0f / (1.0f + exp(-gv)); }
        out_ptr[d] = half(val);
    }
}

kernel void glimmer_fa_gqa16_d128_draft_sk(
    device float *parts [[buffer(0)]],
    device const float4 *Q [[buffer(1)]],
    device const bfloat *draft_kv [[buffer(2)]],
    device const float4 *blk_K [[buffer(3)]],
    device const float4 *blk_V [[buffer(4)]],
    constant glimmer_draft_attn_params_t &p [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n_splits = p.pad[0], part_stride = p.pad[1];
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = tgpig.x, tok0 = tgpig.y * 2u, s_id = tgpig.z;
    if (tok0 >= p.rows || s_id >= n_splits) return;
    uint nt_q = min(2u, p.rows - tok0);
    uint min_ctx = (p.sliding_window > 0u && (p.ctx_len + tok0 + 1u) > p.sliding_window)
                       ? (p.ctx_len + tok0 + 1u - p.sliding_window) : 0u;
    uint total_k = (p.ctx_len > min_ctx) ? (p.ctx_len - min_ctx) : 0u;
    uint chunk = (total_k + n_splits - 1u) / n_splits;
    uint sp_lo = min_ctx + s_id * chunk;
    uint sp_hi = min(sp_lo + chunk, p.ctx_len);
    uint blk_end = p.is_causal ? min(tok0 + nt_q, p.rows) : p.rows;
    bool do_blk = (s_id == 0u && blk_end > 0u);
    if (sp_lo >= sp_hi && !do_blk) {
        uint qh = tid >> 3u, qt = tid & 1u;
        if (qt < nt_q && qh < gqa && (tid & 7u) < 2u) {
            uint h = kvh * gqa + qh;
            ulong p_idx = ((ulong(tok0 + qt) * p.n_heads + h) * n_splits + s_id) * part_stride;
            parts[p_idx + 0u] = -1e30f;
            parts[p_idx + 1u] = 0.0f;
        }
        return;
    }

    float scale = rsqrt(128.0f);
    uint kv_dim = p.n_kv_heads * 128u;
    ulong pos_stride = ulong(p.n_layers) * 2u * kv_dim;
    threadgroup half sq[32 * 128];
    threadgroup half skv[32 * 128];
    {
        uint qr = tid >> 2u, qc = (tid & 3u) * 8u, qt = qr >> 4u, qh = qr & 15u, h = kvh * gqa + qh;
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq + qr * 128u + qc * 4u);
        if (qt < nt_q && qh < gqa) {
            device const float4 *qp = Q + ((ulong(tok0 + qt) * p.n_heads + h) * 128u) / 4u + qc;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(qp[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sq4[j] = half4(0.0h);
        }
    }
    float row_m = -1e30f, row_l = 0.0f;
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint q_row0 = simd * 8u;
    ushort rl = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    uint my_row_idx = q_row0 + rl;
    uint my_qt = my_row_idx >> 4u;
    uint my_r = tok0 + my_qt;
    uint my_lim = p.ctx_len + my_r;
    uint my_min_k = (p.sliding_window > 0u && my_lim + 1u > p.sliding_window) ? (my_lim + 1u - p.sliding_window) : 0u;
    bool my_valid_row = (my_qt < nt_q) && ((my_row_idx & 15u) < gqa);
    bool has_tile = false;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = sp_lo; t0 < sp_hi; t0 += 32u) {
        uint tn = min(32u, sp_hi - t0);
        {
            uint kt = tid >> 2u, kc = (tid & 3u) * 32u;
            threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 128u + kc);
            if (kt < tn) {
                device const bfloat4 *kp4 = (device const bfloat4 *)(draft_kv + ulong(t0 + kt) * pos_stride + ulong(p.layer_idx) * 2u * kv_dim + kvh * 128u + kc);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(float4(kp4[j]));
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 ms[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) ms[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0u; dd < 128u; dd += 8u) {
            simdgroup_half8x8 qa, kb0, kb1, kb2, kb3;
            simdgroup_load(qa, &sq[q_row0 * 128u + dd], 128);
            simdgroup_load(kb0, &skv[0 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb2, &skv[16 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_load(kb3, &skv[24 * 128u + dd], 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms[0], qa, kb0, ms[0]);
            simdgroup_multiply_accumulate(ms[1], qa, kb1, ms[1]);
            simdgroup_multiply_accumulate(ms[2], qa, kb2, ms[2]);
            simdgroup_multiply_accumulate(ms[3], qa, kb3, ms[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint kt = tid >> 2u, kc = (tid & 3u) * 32u;
            threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 128u + kc);
            if (kt < tn) {
                device const bfloat4 *vp4 = (device const bfloat4 *)(draft_kv + ulong(t0 + kt) * pos_stride + ulong(p.layer_idx) * 2u * kv_dim + kv_dim + kvh * 128u + kc);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(float4(vp4[j]));
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(0.0h);
            }
        }
        float s[8];
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint c0 = k * 8u + fc;
            s[k * 2u + 0u] = (my_valid_row && c0 < tn && t0 + c0 >= my_min_k) ? ms[k].thread_elements()[0] * scale : -1e30f;
            s[k * 2u + 1u] = (my_valid_row && c0 + 1u < tn && t0 + c0 + 1u >= my_min_k) ? ms[k].thread_elements()[1] * scale : -1e30f;
        }
        float rm = max(max(max(s[0], s[1]), max(s[2], s[3])), max(max(s[4], s[5]), max(s[6], s[7])));
        rm = max(rm, simd_shuffle_xor(rm, 1u));
        rm = max(rm, simd_shuffle_xor(rm, 8u));
        float rmax = max(row_m, rm);
        float alpha = (row_l > 0.0f) ? exp(row_m - rmax) : 0.0f;
        simdgroup_half8x8 pa[4];
        float ls = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float p0 = (s[k * 2u + 0u] > -1e20f) ? exp(s[k * 2u + 0u] - rmax) : 0.0f;
            float p1 = (s[k * 2u + 1u] > -1e20f) ? exp(s[k * 2u + 1u] - rmax) : 0.0f;
            pa[k].thread_elements()[0] = half(p0);
            pa[k].thread_elements()[1] = half(p1);
            ls += p0 + p1;
        }
        ls += simd_shuffle_xor(ls, 1u);
        ls += simd_shuffle_xor(ls, 8u);
        row_m = rmax;
        row_l = row_l * alpha + ls;
        if (has_tile) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                mo[j].thread_elements()[0] *= alpha;
                mo[j].thread_elements()[1] *= alpha;
            }
        }
        has_tile = true;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &skv[(k * 8u) * 128u + j * 8u], 128);
                simdgroup_multiply_accumulate(mo[j], pa[k], vb, mo[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (do_blk) {
        for (uint b0 = 0u; b0 < blk_end; b0 += 32u) {
            uint bn = min(32u, blk_end - b0);
            {
                uint kt = tid >> 2u, kc = (tid & 3u) * 8u;
                threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 128u + kc * 4u);
                if (kt < bn) {
                    device const float4 *kp4 = blk_K + ((ulong(b0 + kt) * kv_dim + kvh * 128u) >> 2u) + kc;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(kp4[j]);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 ms[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) ms[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint dd = 0u; dd < 128u; dd += 8u) {
                simdgroup_half8x8 qa, kb0, kb1, kb2, kb3;
                simdgroup_load(qa, &sq[q_row0 * 128u + dd], 128);
                simdgroup_load(kb0, &skv[0 * 128u + dd], 128, ulong2(0, 0), true);
                simdgroup_load(kb1, &skv[8 * 128u + dd], 128, ulong2(0, 0), true);
                simdgroup_load(kb2, &skv[16 * 128u + dd], 128, ulong2(0, 0), true);
                simdgroup_load(kb3, &skv[24 * 128u + dd], 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ms[0], qa, kb0, ms[0]);
                simdgroup_multiply_accumulate(ms[1], qa, kb1, ms[1]);
                simdgroup_multiply_accumulate(ms[2], qa, kb2, ms[2]);
                simdgroup_multiply_accumulate(ms[3], qa, kb3, ms[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                uint kt = tid >> 2u, kc = (tid & 3u) * 8u;
                threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 128u + kc * 4u);
                if (kt < bn) {
                    device const float4 *vp4 = blk_V + ((ulong(b0 + kt) * kv_dim + kvh * 128u) >> 2u) + kc;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(vp4[j]);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(0.0h);
                }
            }
            float s[8];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint c0 = k * 8u + fc;
                uint br0 = b0 + c0, br1 = br0 + 1u;
                bool ok0 = my_valid_row && (c0 < bn) && (p.is_causal == 0u || br0 <= my_r) && (p.ctx_len + br0 >= my_min_k);
                bool ok1 = my_valid_row && (c0 + 1u < bn) && (p.is_causal == 0u || br1 <= my_r) && (p.ctx_len + br1 >= my_min_k);
                s[k * 2u + 0u] = ok0 ? ms[k].thread_elements()[0] * scale : -1e30f;
                s[k * 2u + 1u] = ok1 ? ms[k].thread_elements()[1] * scale : -1e30f;
            }
            float rm = max(max(max(s[0], s[1]), max(s[2], s[3])), max(max(s[4], s[5]), max(s[6], s[7])));
            rm = max(rm, simd_shuffle_xor(rm, 1u));
            rm = max(rm, simd_shuffle_xor(rm, 8u));
            float rmax = max(row_m, rm);
            float alpha = (row_l > 0.0f) ? exp(row_m - rmax) : 0.0f;
            simdgroup_half8x8 pa[4];
            float ls = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                float p0 = (s[k * 2u + 0u] > -1e20f) ? exp(s[k * 2u + 0u] - rmax) : 0.0f;
                float p1 = (s[k * 2u + 1u] > -1e20f) ? exp(s[k * 2u + 1u] - rmax) : 0.0f;
                pa[k].thread_elements()[0] = half(p0);
                pa[k].thread_elements()[1] = half(p1);
                ls += p0 + p1;
            }
            ls += simd_shuffle_xor(ls, 1u);
            ls += simd_shuffle_xor(ls, 8u);
            row_m = rmax;
            row_l = row_l * alpha + ls;
            if (has_tile) {
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    mo[j].thread_elements()[0] *= alpha;
                    mo[j].thread_elements()[1] *= alpha;
                }
            }
            has_tile = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    simdgroup_half8x8 vb;
                    simdgroup_load(vb, &skv[(k * 8u) * 128u + j * 8u], 128);
                    simdgroup_multiply_accumulate(mo[j], pa[k], vb, mo[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sout = (threadgroup float *)sq;
    threadgroup float s_m[32], s_l[32];
    if ((lane & 9u) == 0u) { s_m[my_row_idx] = row_m; s_l[my_row_idx] = row_l; }
    for (uint half_q = 0u; half_q < 2u; ++half_q) {
        if (half_q < nt_q) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((simd >> 1u) == half_q) {
                uint sg_r = (simd & 1u) * 8u;
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) simdgroup_store(mo[j], sout + sg_r * 128u + j * 8u, 128);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint qh = tid >> 3u, dc0 = (tid & 7u) * 16u;
            if (qh < gqa) {
                uint h = kvh * gqa + qh;
                ulong p_idx = ((ulong(tok0 + half_q) * p.n_heads + h) * n_splits + s_id) * part_stride;
                if ((tid & 7u) == 0u) {
                    parts[p_idx + 0u] = s_m[half_q * 16u + qh];
                    parts[p_idx + 1u] = s_l[half_q * 16u + qh];
                }
                for (uint c = 0u; c < 4u; ++c) {
                    uint dc = dc0 + c * 4u;
                    *(device float4 *)(parts + p_idx + 2u + dc) = *(threadgroup const float4 *)(sout + qh * 128u + dc);
                }
            }
        }
    }
}

kernel void glimmer_draft_attn_combine_h(
    device half *out_h [[buffer(0)]],
    device const float *parts [[buffer(1)]],
    constant glimmer_attn_sk_params_t &p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tg_id.x, t = tg_id.y;
    if (h >= p.n_heads || t >= p.T) return;
    ulong base_idx = (ulong(t) * p.n_heads + h) * p.n_splits * p.part_stride;
    device const float *bp = parts + base_idx;
    float g_max = -1e30f;
    bool any_s = false;
    for (uint s = 0u; s < p.n_splits; s++) {
        float sm = bp[ulong(s) * p.part_stride + 1u];
        if (sm > 0.0f) {
            float mx = bp[ulong(s) * p.part_stride];
            g_max = any_s ? max(g_max, mx) : mx;
            any_s = true;
        }
    }
    float g_sum = 0.0f;
    float scs[16];
    for (uint s = 0u; s < p.n_splits; s++) {
        float sm = bp[ulong(s) * p.part_stride + 1u];
        float sc = (sm > 0.0f) ? exp(bp[ulong(s) * p.part_stride] - g_max) : 0.0f;
        scs[s] = sc;
        g_sum += sm * sc;
    }
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    device half *out_ptr = out_h + (ulong(t) * p.n_heads + h) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_splits; s++) {
            if (scs[s] > 0.0f) acc += bp[ulong(s) * p.part_stride + 2u + d] * scs[s];
        }
        out_ptr[d] = half(acc * inv_sum);
    }
}

kernel void glimmer_draft_conv_prep_h(
    device half *out_h [[buffer(0)]],
    device const half *input_h [[buffer(1)]],
    device const float *dynamic_w [[buffer(2)]],
    device const uchar *base_kernel [[buffer(3)]],
    constant glimmer_draft_conv_params_t &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.rows * p.hidden;
    if (gid >= total) return;
    uint row = gid / p.hidden, ch = gid % p.hidden;
    uint conv_groups = p.hidden / p.conv_group_size;
    uint cg = ch / p.conv_group_size;
    uint dyn_stride = 4u * conv_groups;
    float b0 = read_scalar(base_kernel, ch, p.w_dtype);
    float b1 = read_scalar(base_kernel, ulong(p.hidden) + ch, p.w_dtype);
    float d0 = dynamic_w[ulong(row) * dyn_stride + cg];
    float d1 = dynamic_w[ulong(row) * dyn_stride + conv_groups + cg];
    float val = float(input_h[gid]) * (b0 + d0);
    if (row > 0u) val += float(input_h[ulong(row - 1u) * p.hidden + ch]) * (b1 + d1);
    out_h[gid] = half(val);
}

kernel void glimmer_draft_attn_h(
    device half *out_h [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const bfloat *draft_kv [[buffer(2)]],
    device const float *blk_K [[buffer(3)]],
    device const float *blk_V [[buffer(4)]],
    constant glimmer_draft_attn_params_t &p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tg_id.x, r = tg_id.y;
    if (h >= p.n_heads || r >= p.rows) return;
    uint gqa_ratio = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa_ratio;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    ulong pos_stride = ulong(p.n_layers) * 2u * kv_dim;
    float score_scale = rsqrt(float(p.head_dim));
    uint q_pos = p.ctx_len + r;
    uint ctx_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window) ? (q_pos + 1u - p.sliding_window) : 0u;
    device const float *q_ptr = Q + (ulong(r) * p.n_heads + h) * p.head_dim;
    float q_reg[8];
    uint n_reg = (p.head_dim + 31u) >> 5u;
    if (n_reg > 8u) n_reg = 8u;
    for (uint i = 0u; i < n_reg; i++) { uint d = lane + i * 32u; q_reg[i] = (d < p.head_dim) ? q_ptr[d] : 0.0f; }
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool has_val = false;
    float row_max = -1e30f, row_sum = 0.0f;
    for (uint kp = ctx_start + sg; kp < p.ctx_len; kp += 4u) {
        device const bfloat *slot = draft_kv + ulong(kp) * pos_stride + ulong(p.layer_idx) * 2u * kv_dim;
        device const bfloat *k_ptr = slot + kvh * p.head_dim;
        device const bfloat *v_ptr = slot + kv_dim + kvh * p.head_dim;
        float dot_qk = 0.0f;
        for (uint i = 0u; i < n_reg; i++) { uint d = lane + i * 32u; if (d < p.head_dim) dot_qk += q_reg[i] * float(k_ptr[d]); }
        dot_qk = simd_sum(dot_qk) * score_scale;
        float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
        float alpha = has_val ? exp(row_max - new_max) : 0.0f;
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w; row_max = new_max; has_val = true;
        for (uint i = 0u; i < n_reg; i++) { uint d = lane + i * 32u; if (d < p.head_dim) o_reg[i] = o_reg[i] * alpha + w * float(v_ptr[d]); }
    }
    uint blk_end = p.is_causal ? (r + 1u) : p.rows;
    for (uint br = sg; br < blk_end; br += 4u) {
        device const float *k_ptr = blk_K + (ulong(br) * p.n_kv_heads + kvh) * p.head_dim;
        device const float *v_ptr = blk_V + (ulong(br) * p.n_kv_heads + kvh) * p.head_dim;
        float dot_qk = 0.0f;
        for (uint i = 0u; i < n_reg; i++) { uint d = lane + i * 32u; if (d < p.head_dim) dot_qk += q_reg[i] * k_ptr[d]; }
        dot_qk = simd_sum(dot_qk) * score_scale;
        float new_max = has_val ? max(row_max, dot_qk) : dot_qk;
        float alpha = has_val ? exp(row_max - new_max) : 0.0f;
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w; row_max = new_max; has_val = true;
        for (uint i = 0u; i < n_reg; i++) { uint d = lane + i * 32u; if (d < p.head_dim) o_reg[i] = o_reg[i] * alpha + w * v_ptr[d]; }
    }
    threadgroup float sg_max[4], sg_sum[4], sg_out[4 * 256];
    if (lane == 0u) { sg_max[sg] = has_val ? row_max : -1e30f; sg_sum[sg] = has_val ? row_sum : 0.0f; }
    for (uint i = 0u; i < n_reg; i++) { uint d = lane + i * 32u; if (d < p.head_dim) sg_out[sg * 256u + d] = o_reg[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_max = -1e30f;
    bool any_sg = false;
    for (uint s = 0u; s < 4u; s++) if (sg_sum[s] > 0.0f) { g_max = any_sg ? max(g_max, sg_max[s]) : sg_max[s]; any_sg = true; }
    float g_sum = 0.0f, scales_s[4];
    for (uint s = 0u; s < 4u; s++) { float sc = (sg_sum[s] > 0.0f) ? exp(sg_max[s] - g_max) : 0.0f; scales_s[s] = sc; g_sum += sg_sum[s] * sc; }
    device half *out_ptr = out_h + (ulong(r) * p.n_heads + h) * p.head_dim;
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; s++) acc += sg_out[s * 256u + d] * scales_s[s];
        out_ptr[d] = half(acc * inv_sum);
    }
}

/* Convert Affine4 g64 slice [row_off..row_off+N_slice, col_off..col_off+K_slice] -> transposed INT8 [K_slice, N_slice] + half scales [N_slice] */
kernel void glimmer_af4_to_i8_t(
    device char *out_i8 [[buffer(0)]],
    device half *scales_out [[buffer(1)]],
    device const uint *W [[buffer(2)]],
    device const uchar *scales [[buffer(3)]],
    device const uchar *biases [[buffer(4)]],
    constant glimmer_af4_i8_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    uint r_local = tid & 31u;
    uint k_sub = tid >> 5u;
    uint r_out = tg * 32u + r_local;
    bool r_ok = (r_out < p.N_slice);
    uint r_in = r_ok ? (p.row_off + r_out) : 0u;

    uint ng_full = p.K_full >> 6u, pc_full = p.K_full >> 3u;
    uint g0 = p.col_off >> 6u, ng_slice = p.K_slice >> 6u;
    ulong wb = ulong(r_in) * pc_full, gb = ulong(r_in) * ng_full;

    float amax = 0.0f;
    if (r_ok) {
        for (uint g = k_sub; g < ng_slice; g += 4u) {
            uint gi = g0 + g;
            float d = read_scalar(scales, gb + gi, p.scale_dtype);
            float mn = read_scalar(biases, gb + gi, p.scale_dtype);
            uint4 qu = gl_ld_u32x4_fc(W, wb + gi * 8u + 0u, p.w_shift);
            uint4 qv = gl_ld_u32x4_fc(W, wb + gi * 8u + 4u, p.w_shift);
            uint words[8] = { qu.x, qu.y, qu.z, qu.w, qv.x, qv.y, qv.z, qv.w };
            for (uint i = 0u; i < 8u; ++i) {
                uint q = words[i];
                for (uint s = 0u; s < 8u; ++s) {
                    float v = abs(fma(float((q >> (s * 4u)) & 15u), d, mn));
                    amax = max(amax, v);
                }
            }
        }
    }

    threadgroup float smax[4 * 32];
    smax[k_sub * 32u + r_local] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_sub == 0u && r_ok) {
        float m = max(max(smax[r_local], smax[32u + r_local]), max(smax[64u + r_local], smax[96u + r_local]));
        float sc = (m > 0.0f) ? float(half(m / 127.0f)) : 1.0f;
        if (sc == 0.0f) sc = 1e-6f;
        smax[r_local] = sc;
        scales_out[r_out] = half(sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = r_ok ? (1.0f / smax[r_local]) : 0.0f;

    threadgroup char tile[64 * 32];
    for (uint g = 0u; g < ng_slice; ++g) {
        if (r_ok) {
            uint gi = g0 + g;
            float d = read_scalar(scales, gb + gi, p.scale_dtype);
            float mn = read_scalar(biases, gb + gi, p.scale_dtype);
            uint2 q2 = gl_ld_u32x2_fc(W, wb + gi * 8u + k_sub * 2u, p.w_shift);
            for (uint s = 0u; s < 8u; ++s) {
                float v0 = fma(float((q2.x >> (s * 4u)) & 15u), d, mn);
                float v1 = fma(float((q2.y >> (s * 4u)) & 15u), d, mn);
                tile[(k_sub * 16u + s) * 32u + r_local]      = char(clamp(rint(v0 * inv_sc), -127.0f, 127.0f));
                tile[(k_sub * 16u + 8u + s) * 32u + r_local] = char(clamp(rint(v1 * inv_sc), -127.0f, 127.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_base = g * 64u;
        for (uint c = 0u; c < 16u; ++c) {
            uint kl = k_sub * 16u + c;
            if (r_ok) {
                out_i8[ulong(k_base + kl) * p.N_slice + r_out] = tile[kl * 32u + r_local];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void glimmer_prep_verify_toks(
    device int *out_toks [[buffer(0)]],
    device const int *draft_ids [[buffer(1)]],
    constant glimmer_prep_verify_params_t &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) out_toks[0] = p.anchor;
    else if (gid <= p.n_draft) out_toks[gid] = draft_ids[gid - 1u];
}

kernel void glimmer_draft_select_chain_conf_f32(
    device int *out_tokens [[buffer(0)]],
    device const int *cand_ids [[buffer(1)]],
    device const float *cand_vals [[buffer(2)]],
    device const float *sel_hidden [[buffer(3)]],
    device const uchar *pred_cb [[buffer(4)]],
    device const uchar *succ_cb [[buffer(5)]],
    constant glimmer_selector_params_t &p [[buffer(6)]],
    device float *out_conf [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float ctx_vec[256];
    threadgroup float cand_scores[16];
    threadgroup int pred_tok;

    uint rank_lim = min(p.rank, 256u);
    if (tid == 0u) pred_tok = p.anchor;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < p.rows; r++) {
        uint safe_pred = (pred_tok >= 0 && uint(pred_tok) < p.vocab) ? uint(pred_tok) : 0u;
        if (tid < rank_lim) {
            float pv = as_type<float>(uint(ld_u16_unaligned(pred_cb + (ulong(safe_pred) * p.rank + tid) * 2u)) << 16u);
            float hv = sel_hidden[ulong(r) * p.rank + tid];
            ctx_vec[tid] = pv * hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c_base = sg; c_base < 16u; c_base += 8u) {
            int cid = cand_ids[ulong(r) * 16u + c_base];
            uint safe_c = (cid >= 0 && uint(cid) < p.vocab) ? uint(cid) : 0u;
            float dot_s = 0.0f;
            for (uint d = lane; d < rank_lim; d += 32u) {
                float sv = as_type<float>(uint(ld_u16_unaligned(succ_cb + (ulong(safe_c) * p.rank + d) * 2u)) << 16u);
                dot_s += ctx_vec[d] * sv;
            }
            dot_s = simd_sum(dot_s);
            if (lane == 0u) {
                cand_scores[c_base] = cand_vals[ulong(r) * 16u + c_base] + dot_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s = cand_scores[0];
            int best_id = cand_ids[ulong(r) * 16u + 0u];
            for (uint c = 1u; c < 16u; c++) {
                if (cand_scores[c] > best_s) {
                    best_s = cand_scores[c];
                    best_id = cand_ids[ulong(r) * 16u + c];
                }
            }
            float max_v = cand_vals[ulong(r) * 16u + 0u];
            float chosen_v = max_v;
            for (uint c = 0u; c < 16u; c++) {
                float cv = cand_vals[ulong(r) * 16u + c];
                if (cv > max_v) max_v = cv;
                if (cand_ids[ulong(r) * 16u + c] == best_id) chosen_v = cv;
            }
            float sum_e = 0.0f;
            for (uint c = 0u; c < 16u; c++) {
                sum_e += exp(cand_vals[ulong(r) * 16u + c] - max_v);
            }
            out_conf[r] = (sum_e > 0.0f) ? (exp(chosen_v - max_v) / sum_e) : 0.0f;
            out_tokens[r] = best_id;
            pred_tok = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void glimmer_draft_qknrk_f32(
    device float *Q [[buffer(0)]],
    device float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device bfloat *draft_kv [[buffer(3)]],
    device const uchar *q_w [[buffer(4)]],
    device const uchar *k_w [[buffer(5)]],
    constant glimmer_draft_qknrk_params_t &p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint total_q = p.rows * p.n_heads;
    uint total_all = total_q + p.rows * p.n_kv_heads;
    if (tg_id >= total_all) return;

    bool is_q = (tg_id < total_q);
    uint local_id = is_q ? tg_id : (tg_id - total_q);
    uint heads = is_q ? p.n_heads : p.n_kv_heads;
    uint row = local_id / heads;
    uint h = local_id % heads;
    uint kv_dim = p.n_kv_heads * p.head_dim;

    device float *vec = (is_q ? Q : K) + (ulong(row) * heads + h) * p.head_dim;
    device const uchar *wbuf = is_q ? q_w : k_w;

    threadgroup float tmp[256];
    threadgroup float smem[4];

    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float v = vec[d];
        tmp[d] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = smem[0] + smem[1] + smem[2] + smem[3];
        smem[0] = rsqrt(total / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];

    for (uint d = tid; d < p.head_dim; d += 128u) {
        tmp[d] *= inv * read_scalar(wbuf, d, p.w_dtype);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_d = p.head_dim >> 1u;
    if (p.rope_theta > 0.0f) {
        float pos = float(p.start_pos + row);
        float neg_log2_theta = -log2(p.rope_theta) / float(p.head_dim);
        for (uint pair = tid; pair < half_d; pair += 128u) {
            float freq = exp2(float(2u * pair) * neg_log2_theta);
            float angle = pos * freq;
            float c = cos(angle);
            float s = sin(angle);
            float x0 = tmp[pair];
            float x1 = tmp[pair + half_d];
            tmp[pair] = x0 * c - x1 * s;
            tmp[pair + half_d] = x1 * c + x0 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q || p.store_kv == 0u) {
        for (uint d = tid; d < p.head_dim; d += 128u) vec[d] = tmp[d];
    } else {
        uint abs_pos = p.start_pos + row;
        if (abs_pos < p.max_ctx) {
            ulong pos_stride = ulong(p.n_layers) * 2u * kv_dim;
            device bfloat *dst_k = draft_kv + ulong(abs_pos) * pos_stride + ulong(p.layer_idx) * 2u * kv_dim + ulong(h) * p.head_dim;
            device bfloat *dst_v = dst_k + kv_dim;
            device const float *v_src = V + (ulong(row) * p.n_kv_heads + h) * p.head_dim;
            for (uint d = tid; d < p.head_dim; d += 128u) {
                dst_k[d] = bfloat(tmp[d]);
                dst_v[d] = bfloat(v_src[d]);
            }
        }
    }
}

inline void gl_load_xm_sb_h(
    threadgroup const half *sb, uint stride, uint ko, ushort fc, thread simdgroup_half8x8 Xm[8])
{
    threadgroup const half *pa = sb + ulong(fc) * stride + ko;
    threadgroup const half *pb = sb + ulong(fc + 1u) * stride + ko;
    half4 a0 = *(threadgroup const half4 *)pa, a1 = *(threadgroup const half4 *)(pa + 8u);
    half4 b0 = *(threadgroup const half4 *)pb, b1 = *(threadgroup const half4 *)(pb + 8u);
    Xm[0].thread_elements()[0] = a0.x; Xm[0].thread_elements()[1] = b0.x;
    Xm[1].thread_elements()[0] = a0.y; Xm[1].thread_elements()[1] = b0.y;
    Xm[2].thread_elements()[0] = a0.z; Xm[2].thread_elements()[1] = b0.z;
    Xm[3].thread_elements()[0] = a0.w; Xm[3].thread_elements()[1] = b0.w;
    Xm[4].thread_elements()[0] = a1.x; Xm[4].thread_elements()[1] = b1.x;
    Xm[5].thread_elements()[0] = a1.y; Xm[5].thread_elements()[1] = b1.y;
    Xm[6].thread_elements()[0] = a1.z; Xm[6].thread_elements()[1] = b1.z;
    Xm[7].thread_elements()[0] = a1.w; Xm[7].thread_elements()[1] = b1.w;
}

inline void gl_affine8_mma8(
    uint4 qu, half d, half b, thread const simdgroup_half8x8 Xm[8], thread simdgroup_float8x8 &mc)
{
    half4 q0 = fma(half4(ushort4(qu.x & 255u, (qu.x >> 8u) & 255u, (qu.x >> 16u) & 255u, qu.x >> 24u)), d, b);
    half4 q1 = fma(half4(ushort4(qu.y & 255u, (qu.y >> 8u) & 255u, (qu.y >> 16u) & 255u, qu.y >> 24u)), d, b);
    half4 q2 = fma(half4(ushort4(qu.z & 255u, (qu.z >> 8u) & 255u, (qu.z >> 16u) & 255u, qu.z >> 24u)), d, b);
    half4 q3 = fma(half4(ushort4(qu.w & 255u, (qu.w >> 8u) & 255u, (qu.w >> 16u) & 255u, qu.w >> 24u)), d, b);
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

inline float gl_q8_dot16_f(uint4 q, float4 x0, float4 x1, float4 x2, float4 x3)
{
    float4 a = float4(ushort4(q.x & 255u, (q.x >> 8u) & 255u, (q.x >> 16u) & 255u, q.x >> 24u)) * x0;
    a = fma(float4(ushort4(q.y & 255u, (q.y >> 8u) & 255u, (q.y >> 16u) & 255u, q.y >> 24u)), x1, a);
    a = fma(float4(ushort4(q.z & 255u, (q.z >> 8u) & 255u, (q.z >> 16u) & 255u, q.z >> 24u)), x2, a);
    a = fma(float4(ushort4(q.w & 255u, (q.w >> 8u) & 255u, (q.w >> 16u) & 255u, q.w >> 24u)), x3, a);
    return (a.x + a.y) + (a.z + a.w);
}

kernel void glimmer_affine8_matvec_g64_u4_h(
    device float *y [[buffer(0)]],
    device const uint4 *W16 [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half4 *Xh4 [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= p.N) return;

    uint ng = p.K >> 6u;
    uint q_cols = p.K >> 4u;
    uint b_idx = lane >> 2u;
    uint q_sub = lane & 3u;
    uint base_lane = lane & ~3u;
    uint b_off = p.w_shift;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);
    ulong wb0 = ulong(r0) * q_cols, wb1 = ulong(r1) * q_cols;
    ulong gb0 = ulong(r0) * ng, gb1 = ulong(r1) * ng;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b0 = 0u; b0 < ng; b0 += 8u) {
        uint b = b0 + b_idx;
        bool active = (b < ng);
        uint col_q = (b0 << 2u) + lane;
        uint q_clamped = min(col_q, q_cols - 1u);

        uint4 w0 = W16[wb0 + q_clamped];
        uint4 w1 = W16[wb1 + q_clamped];
        if (!FC_ALIGNED_W && b_off != 0u) {
            bool need_next_mem = (lane == 31u || (col_q + 1u == q_cols));
            uint4 n0 = simd_shuffle_down(w0, 1u);
            uint4 n1 = simd_shuffle_down(w1, 1u);
            if (need_next_mem) {
                n0 = W16[wb0 + q_clamped + 1u];
                n1 = W16[wb1 + q_clamped + 1u];
            }
            w0 = gl_extract_u32x4(w0, n0, b_off);
            w1 = gl_extract_u32x4(w1, n1, b_off);
        }

        float s0 = (active && q_sub == 0u) ? float(gl_read_scalar_h_fc(scales, gb0 + b, p.scale_dtype)) : 0.0f;
        float m0 = (active && q_sub == 0u) ? float(gl_read_scalar_h_fc(biases, gb0 + b, p.scale_dtype)) : 0.0f;
        float s1 = (active && q_sub == 0u) ? float(gl_read_scalar_h_fc(scales, gb1 + b, p.scale_dtype)) : 0.0f;
        float m1 = (active && q_sub == 0u) ? float(gl_read_scalar_h_fc(biases, gb1 + b, p.scale_dtype)) : 0.0f;
        s0 = simd_shuffle(s0, base_lane); m0 = simd_shuffle(m0, base_lane);
        s1 = simd_shuffle(s1, base_lane); m1 = simd_shuffle(m1, base_lane);

        if (active) {
            uint xo = col_q << 2u;
            float4 x0 = float4(Xh4[xo + 0u]), x1 = float4(Xh4[xo + 1u]);
            float4 x2 = float4(Xh4[xo + 2u]), x3 = float4(Xh4[xo + 3u]);
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float d0 = gl_q8_dot16_f(w0, x0, x1, x2, x3);
            float d1 = gl_q8_dot16_f(w1, x0, x1, x2, x3);
            a0 = fma(d0, s0, fma(sx, m0, a0));
            a1 = fma(d1, s1, fma(sx, m1, a1));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        if (p.add_res) {
            y[row0] += a0;
            if (row0 + 1u < p.N) y[row0 + 1u] += a1;
        } else {
            y[row0] = a0;
            if (row0 + 1u < p.N) y[row0 + 1u] = a1;
        }
    }
}

kernel void glimmer_affine8_n16_2sg_sb_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 2u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[8 * 64];
    uint rx = tid >> 3u, cx = (tid & 7u) * 8u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        half d = gl_read_scalar_h_fc(scales, gb + g, p.scale_dtype);
        half b = gl_read_scalar_h_fc(biases, gb + g, p.scale_dtype);
        uint4 qu = gl_ld_u32x4_fc(W, wb + g * 16u + cc * 4u, p.w_shift);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_affine8_mma8(qu, d, b, Xm, mc);
    }
    if (row < N) {
        if (p.add_res) {
            if (fc < T)      Y[ulong(fc) * N + row]      += mc.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += mc.thread_elements()[1];
        } else {
            if (fc < T)      Y[ulong(fc) * N + row]      = mc.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = mc.thread_elements()[1];
        }
    }
}

kernel void glimmer_affine8_t16_n16_2sg_sb_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 2u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[16 * 64];
    uint rx = tid >> 2u, cx = (tid & 3u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        half d = gl_read_scalar_h_fc(scales, gb + g, p.scale_dtype);
        half b = gl_read_scalar_h_fc(biases, gb + g, p.scale_dtype);
        uint4 qu = gl_ld_u32x4_fc(W, wb + g * 16u + cc * 4u, p.w_shift);
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_affine8_mma8(qu, d, b, Xm, mc0);
        gl_load_xm_sb_h(sb, 64u, x_off_local, 8u + fc, Xm);
        gl_affine8_mma8(qu, d, b, Xm, mc1);
    }
    if (row < N) {
        if (p.add_res) {
            if (fc < T)           Y[ulong(fc) * N + row]           += mc0.thread_elements()[0];
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + row]      += mc0.thread_elements()[1];
            if (8u + fc < T)      Y[ulong(8u + fc) * N + row]      += mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] += mc1.thread_elements()[1];
        } else {
            if (fc < T)           Y[ulong(fc) * N + row]           = mc0.thread_elements()[0];
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + row]      = mc0.thread_elements()[1];
            if (8u + fc < T)      Y[ulong(8u + fc) * N + row]      = mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = mc1.thread_elements()[1];
        }
    }
}

kernel void glimmer_affine8_gemm_swz_64x32_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint k_st = p.K_stride ? p.K_stride : K;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 32u;
    uint nb = K >> 5u, ng_st = k_st >> 6u, pc_st = k_st >> 2u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0;
    bool ok0 = (tok_g0 < M);
    uint im_x0 = r_x0 >> 3u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 4u + im_x0;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc_st, gb = ulong(row_g) * ng_st;
    for (uint b = 0u; b < nb; ++b) {
        ulong g = gb + (b >> 1u);
        half d = gl_read_scalar_h_fc(scales, g, p.scale_dtype);
        half mn = gl_read_scalar_h_fc(biases, g, p.scale_dtype);
        uint4 qu = gl_ld_u32x4_fc(W, wb + b * 8u + hi_w * 4u, p.w_shift);
        half4 v0 = fma(half4(ushort4(qu.x & 255u, (qu.x >> 8u) & 255u, (qu.x >> 16u) & 255u, qu.x >> 24u)), d, mn);
        half4 v1 = fma(half4(ushort4(qu.y & 255u, (qu.y >> 8u) & 255u, (qu.y >> 16u) & 255u, qu.y >> 24u)), d, mn);
        half4 v2 = fma(half4(ushort4(qu.z & 255u, (qu.z >> 8u) & 255u, (qu.z >> 16u) & 255u, qu.z >> 24u)), d, mn);
        half4 v3 = fma(half4(ushort4(qu.w & 255u, (qu.w >> 8u) & 255u, (qu.w >> 16u) & 255u, qu.w >> 24u)), d, mn);
        half wv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
        half4 x0a = half4(0.0h), x0b = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 2u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 4u * 64u;
        }
    }

    if (p.add_res == 0u && m0 + 32u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 16u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (sgr * 16u + j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint lm = idx >> 6u, ln = idx & 63u;
            uint gm = m0 + lm, gn = n0 + ln;
            if (gm < M && gn < N) {
                float v = sc[idx];
                if (p.add_res) Y[ulong(gm) * N + gn] += v;
                else Y[ulong(gm) * N + gn] = v;
            }
        }
    }
}

kernel void glimmer_affine4_mv_u4_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint4 *Wg16 [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint4 *Wu16 [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half4 *Xh4 [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_i [[simdgroup_index_in_threadgroup]])
{
    uint row0 = (tg_id * 4u + sg_i) * 2u;
    if (row0 >= p.N) return;

    uint ng = p.K >> 6u;
    uint q_cols = p.K >> 5u;
    uint b_idx = lane >> 1u;
    uint hi = lane & 1u;
    uint even_lane = lane & ~1u;
    uint sh_g = p.w_shift_g;
    uint sh_u = p.w_shift_u;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);
    ulong wb0 = ulong(r0) * q_cols, wb1 = ulong(r1) * q_cols;
    ulong gb0 = ulong(r0) * ng, gb1 = ulong(r1) * ng;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint b0 = 0u; b0 < ng; b0 += 16u) {
        uint b = b0 + b_idx;
        bool active = (b < ng);
        uint col_q = (b0 << 1u) + lane;
        uint q_clamped = min(col_q, q_cols - 1u);

        uint4 wg0 = Wg16[wb0 + q_clamped], wg1 = Wg16[wb1 + q_clamped];
        uint4 wu0 = Wu16[wb0 + q_clamped], wu1 = Wu16[wb1 + q_clamped];
        if (!FC_ALIGNED_W) {
            bool need_next_mem = (lane == 31u || (col_q + 1u == q_cols));
            if (sh_g != 0u) {
                uint4 n0 = simd_shuffle_down(wg0, 1u);
                uint4 n1 = simd_shuffle_down(wg1, 1u);
                if (need_next_mem) { n0 = Wg16[wb0 + q_clamped + 1u]; n1 = Wg16[wb1 + q_clamped + 1u]; }
                wg0 = gl_extract_u32x4(wg0, n0, sh_g);
                wg1 = gl_extract_u32x4(wg1, n1, sh_g);
            }
            if (sh_u != 0u) {
                uint4 n0 = simd_shuffle_down(wu0, 1u);
                uint4 n1 = simd_shuffle_down(wu1, 1u);
                if (need_next_mem) { n0 = Wu16[wb0 + q_clamped + 1u]; n1 = Wu16[wb1 + q_clamped + 1u]; }
                wu0 = gl_extract_u32x4(wu0, n0, sh_u);
                wu1 = gl_extract_u32x4(wu1, n1, sh_u);
            }
        }

        float sg0 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(sg, gb0 + b, p.scale_dtype)) : 0.0f;
        float mg0 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(bg, gb0 + b, p.scale_dtype)) : 0.0f;
        float sg1 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(sg, gb1 + b, p.scale_dtype)) : 0.0f;
        float mg1 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(bg, gb1 + b, p.scale_dtype)) : 0.0f;
        float su0 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(su, gb0 + b, p.scale_dtype)) : 0.0f;
        float mu0 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(bu, gb0 + b, p.scale_dtype)) : 0.0f;
        float su1 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(su, gb1 + b, p.scale_dtype)) : 0.0f;
        float mu1 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(bu, gb1 + b, p.scale_dtype)) : 0.0f;
        sg0 = simd_shuffle(sg0, even_lane); mg0 = simd_shuffle(mg0, even_lane);
        sg1 = simd_shuffle(sg1, even_lane); mg1 = simd_shuffle(mg1, even_lane);
        su0 = simd_shuffle(su0, even_lane); mu0 = simd_shuffle(mu0, even_lane);
        su1 = simd_shuffle(su1, even_lane); mu1 = simd_shuffle(mu1, even_lane);

        if (active) {
            uint xo = col_q << 3u;
            float4 x0 = float4(Xh4[xo + 0u]), x1 = float4(Xh4[xo + 1u]);
            float4 x2 = float4(Xh4[xo + 2u]), x3 = float4(Xh4[xo + 3u]);
            float4 x4 = float4(Xh4[xo + 4u]), x5 = float4(Xh4[xo + 5u]);
            float4 x6 = float4(Xh4[xo + 6u]), x7 = float4(Xh4[xo + 7u]);
            float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            g0 = fma(gl_q4_dot32_f(wg0, x0, x1, x2, x3, x4, x5, x6, x7), sg0, fma(sx, mg0, g0));
            g1 = fma(gl_q4_dot32_f(wg1, x0, x1, x2, x3, x4, x5, x6, x7), sg1, fma(sx, mg1, g1));
            u0 = fma(gl_q4_dot32_f(wu0, x0, x1, x2, x3, x4, x5, x6, x7), su0, fma(sx, mu0, u0));
            u1 = fma(gl_q4_dot32_f(wu1, x0, x1, x2, x3, x4, x5, x6, x7), su1, fma(sx, mu1, u1));
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0u) {
        OutH[row0] = half((g0 / (1.0f + exp(-g0))) * u0);
        if (row0 + 1u < p.N) OutH[row0 + 1u] = half((g1 / (1.0f + exp(-g1))) * u1);
    }
}

kernel void glimmer_affine4_qkvg_mv_u4_h(
    device float *Yq [[buffer(0)]],
    device float *Yk [[buffer(1)]],
    device float *Yv [[buffer(2)]],
    device float *Yg [[buffer(3)]],
    device const uint4 *Wq16 [[buffer(4)]],
    device const uchar *Sq [[buffer(5)]],
    device const uchar *Bq [[buffer(6)]],
    device const uint4 *Wk16 [[buffer(7)]],
    device const uchar *Sk [[buffer(8)]],
    device const uchar *Bk [[buffer(9)]],
    device const uint4 *Wv16 [[buffer(10)]],
    device const uchar *Sv [[buffer(11)]],
    device const uchar *Bv [[buffer(12)]],
    device const uint4 *Wg16 [[buffer(13)]],
    device const uchar *Sg [[buffer(14)]],
    device const uchar *Bg [[buffer(15)]],
    device const half4 *Xh4 [[buffer(16)]],
    constant glimmer_qkvg_params_t &p [[buffer(17)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint g_row0 = (tg_id * 4u + sg) * 2u;
    uint tot_n = (p.q_dim + p.kv_dim) * 2u;
    if (g_row0 >= tot_n) return;

    device const uint4 *W16 = Wg16;
    device const uchar *scales = Sg;
    device const uchar *biases = Bg;
    device float *y = Yg;
    uint row0 = g_row0 - p.q_dim - p.kv_dim * 2u;
    uint N = p.q_dim;
    uint b_off = p.w_sh_g;
    if (g_row0 < p.q_dim) {
        W16 = Wq16; scales = Sq; biases = Bq; y = Yq; row0 = g_row0; N = p.q_dim; b_off = p.w_sh_q;
    } else if (g_row0 < p.q_dim + p.kv_dim) {
        W16 = Wk16; scales = Sk; biases = Bk; y = Yk; row0 = g_row0 - p.q_dim; N = p.kv_dim; b_off = p.w_sh_k;
    } else if (g_row0 < p.q_dim + p.kv_dim * 2u) {
        W16 = Wv16; scales = Sv; biases = Bv; y = Yv; row0 = g_row0 - p.q_dim - p.kv_dim; N = p.kv_dim; b_off = p.w_sh_v;
    }

    uint ng = p.K >> 6u;
    uint q_cols = p.K >> 5u;
    uint b_idx = lane >> 1u;
    uint hi = lane & 1u;
    uint even_lane = lane & ~1u;
    uint r0 = row0, r1 = min(row0 + 1u, N - 1u);
    ulong wb0 = ulong(r0) * q_cols, wb1 = ulong(r1) * q_cols;
    ulong gb0 = ulong(r0) * ng, gb1 = ulong(r1) * ng;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b0 = 0u; b0 < ng; b0 += 16u) {
        uint b = b0 + b_idx;
        bool active = (b < ng);
        uint col_q = (b0 << 1u) + lane;
        uint q_clamped = min(col_q, q_cols - 1u);
        uint4 w0 = W16[wb0 + q_clamped];
        uint4 w1 = W16[wb1 + q_clamped];
        if (!FC_ALIGNED_W && b_off != 0u) {
            bool need_next_mem = (lane == 31u || (col_q + 1u == q_cols));
            uint4 n0 = simd_shuffle_down(w0, 1u);
            uint4 n1 = simd_shuffle_down(w1, 1u);
            if (need_next_mem) { n0 = W16[wb0 + q_clamped + 1u]; n1 = W16[wb1 + q_clamped + 1u]; }
            w0 = gl_extract_u32x4(w0, n0, b_off);
            w1 = gl_extract_u32x4(w1, n1, b_off);
        }
        float s0 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(scales, gb0 + b, p.scale_dtype)) : 0.0f;
        float m0 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(biases, gb0 + b, p.scale_dtype)) : 0.0f;
        float s1 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(scales, gb1 + b, p.scale_dtype)) : 0.0f;
        float m1 = (active && hi == 0u) ? float(gl_read_scalar_h_fc(biases, gb1 + b, p.scale_dtype)) : 0.0f;
        s0 = simd_shuffle(s0, even_lane); m0 = simd_shuffle(m0, even_lane);
        s1 = simd_shuffle(s1, even_lane); m1 = simd_shuffle(m1, even_lane);
        if (active) {
            uint xo = col_q << 3u;
            float4 x0 = float4(Xh4[xo + 0u]), x1 = float4(Xh4[xo + 1u]);
            float4 x2 = float4(Xh4[xo + 2u]), x3 = float4(Xh4[xo + 3u]);
            float4 x4 = float4(Xh4[xo + 4u]), x5 = float4(Xh4[xo + 5u]);
            float4 x6 = float4(Xh4[xo + 6u]), x7 = float4(Xh4[xo + 7u]);
            float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            a0 = fma(gl_q4_dot32_f(w0, x0, x1, x2, x3, x4, x5, x6, x7), s0, fma(sx, m0, a0));
            a1 = fma(gl_q4_dot32_f(w1, x0, x1, x2, x3, x4, x5, x6, x7), s1, fma(sx, m1, a1));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        y[row0] = a0;
        if (row0 + 1u < N) y[row0 + 1u] = a1;
    }
}

kernel void glimmer_affine4_n16_2sg_sb_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg_i * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[8 * 128];
    uint rx = tid >> 3u, cx = (tid & 7u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; g += 2u) {
        half dg0, dg1, bg0, bg1, du0, du1, bu0, bu1;
        gl_rd_bf16_2_fc(sg, gb + g, dg0, dg1);
        gl_rd_bf16_2_fc(bg, gb + g, bg0, bg1);
        gl_rd_bf16_2_fc(su, gb + g, du0, du1);
        gl_rd_bf16_2_fc(bu, gb + g, bu0, bu1);
        uint2 qg0 = gl_ld_u32x2_fc(Wg, wb + g * 8u + cc * 2u, p.w_shift_g);
        uint2 qu0 = gl_ld_u32x2_fc(Wu, wb + g * 8u + cc * 2u, p.w_shift_u);
        uint2 qg1 = gl_ld_u32x2_fc(Wg, wb + (g + 1u) * 8u + cc * 2u, p.w_shift_g);
        uint2 qu1 = gl_ld_u32x2_fc(Wu, wb + (g + 1u) * 8u + cc * 2u, p.w_shift_u);
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 128u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 128u, x_off_local, fc, Xm);
        gl_mma8_magic(qg0, dg0, bg0, Xm, mg);
        gl_mma8_magic(qu0, du0, bu0, Xm, mu);
        gl_load_xm_sb_h(sb, 128u, 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qg1, dg1, bg1, Xm, mg);
        gl_mma8_magic(qu1, du1, bu1, Xm, mu);
    }
    if (row < N) {
        float g0 = mg.thread_elements()[0], g1 = mg.thread_elements()[1];
        float u0 = mu.thread_elements()[0], u1 = mu.thread_elements()[1];
        if (fc < T)      OutH[ulong(fc) * N + row]      = half((g0 / (1.0f + exp(-g0))) * u0);
        if (fc + 1u < T) OutH[ulong(fc + 1u) * N + row] = half((g1 / (1.0f + exp(-g1))) * u1);
    }
}

kernel void glimmer_affine4_t16_n16_2sg_sb_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[16 * 64];
    uint rx = tid >> 2u, cx = (tid & 3u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        half d = gl_read_scalar_h_fc(scales, gb + g, p.scale_dtype);
        half b = gl_read_scalar_h_fc(biases, gb + g, p.scale_dtype);
        uint2 qu = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, p.w_shift);
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc0);
        gl_load_xm_sb_h(sb, 64u, x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc1);
    }
    if (row < N) {
        if (p.add_res) {
            if (fc < T)           Y[ulong(fc) * N + row]           += mc0.thread_elements()[0];
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + row]      += mc0.thread_elements()[1];
            if (8u + fc < T)      Y[ulong(8u + fc) * N + row]      += mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] += mc1.thread_elements()[1];
        } else {
            if (fc < T)           Y[ulong(fc) * N + row]           = mc0.thread_elements()[0];
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + row]      = mc0.thread_elements()[1];
            if (8u + fc < T)      Y[ulong(8u + fc) * N + row]      = mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = mc1.thread_elements()[1];
        }
    }
}

kernel void glimmer_affine4_t16_n16_2sg_sb_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg_i * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[16 * 64];
    uint rx = tid >> 2u, cx = (tid & 3u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        half dg = gl_read_scalar_h_fc(sg, gb + g, p.scale_dtype);
        half bgv = gl_read_scalar_h_fc(bg, gb + g, p.scale_dtype);
        half du = gl_read_scalar_h_fc(su, gb + g, p.scale_dtype);
        half buv = gl_read_scalar_h_fc(bu, gb + g, p.scale_dtype);
        uint2 qg = gl_ld_u32x2_fc(Wg, wb + g * 8u + cc * 2u, p.w_shift_g);
        uint2 qu = gl_ld_u32x2_fc(Wu, wb + g * 8u + cc * 2u, p.w_shift_u);
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_mma8_magic(qg, dg, bgv, Xm, mg0);
        gl_mma8_magic(qu, du, buv, Xm, mu0);
        gl_load_xm_sb_h(sb, 64u, x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qg, dg, bgv, Xm, mg1);
        gl_mma8_magic(qu, du, buv, Xm, mu1);
    }
    if (row < N) {
        float g0 = mg0.thread_elements()[0], g1 = mg0.thread_elements()[1];
        float g2 = mg1.thread_elements()[0], g3 = mg1.thread_elements()[1];
        float u0 = mu0.thread_elements()[0], u1 = mu0.thread_elements()[1];
        float u2 = mu1.thread_elements()[0], u3 = mu1.thread_elements()[1];
        if (fc < T)           OutH[ulong(fc) * N + row]           = half((g0 / (1.0f + exp(-g0))) * u0);
        if (fc + 1u < T)      OutH[ulong(fc + 1u) * N + row]      = half((g1 / (1.0f + exp(-g1))) * u1);
        if (8u + fc < T)      OutH[ulong(8u + fc) * N + row]      = half((g2 / (1.0f + exp(-g2))) * u2);
        if (8u + fc + 1u < T) OutH[ulong(8u + fc + 1u) * N + row] = half((g3 / (1.0f + exp(-g3))) * u3);
    }
}

kernel void glimmer_affine4_qkvg_n16_2sg_sb_h(
    device float *Yq [[buffer(0)]],
    device float *Yk [[buffer(1)]],
    device float *Yv [[buffer(2)]],
    device float *Yg [[buffer(3)]],
    device const uint *Wq [[buffer(4)]],
    device const uchar *Sq [[buffer(5)]],
    device const uchar *Bq [[buffer(6)]],
    device const uint *Wk [[buffer(7)]],
    device const uchar *Sk [[buffer(8)]],
    device const uchar *Bk [[buffer(9)]],
    device const uint *Wv [[buffer(10)]],
    device const uchar *Sv [[buffer(11)]],
    device const uchar *Bv [[buffer(12)]],
    device const uint *Wg [[buffer(13)]],
    device const uchar *Sg [[buffer(14)]],
    device const uchar *Bg [[buffer(15)]],
    device const half *Xh [[buffer(16)]],
    constant glimmer_qkvg_params_t &p [[buffer(17)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint g_n0 = tg * 16u;
    if (g_n0 >= (p.q_dim + p.kv_dim) * 2u) return;
    device const uint *W = Wg;
    device const uchar *scales = Sg;
    device const uchar *biases = Bg;
    device float *Y = Yg;
    uint n0 = g_n0 - p.q_dim - p.kv_dim * 2u;
    uint N = p.q_dim;
    uint w_sh = p.w_sh_g;
    if (g_n0 < p.q_dim) {
        W = Wq; scales = Sq; biases = Bq; Y = Yq; n0 = g_n0; N = p.q_dim; w_sh = p.w_sh_q;
    } else if (g_n0 < p.q_dim + p.kv_dim) {
        W = Wk; scales = Sk; biases = Bk; Y = Yk; n0 = g_n0 - p.q_dim; N = p.kv_dim; w_sh = p.w_sh_k;
    } else if (g_n0 < p.q_dim + p.kv_dim * 2u) {
        W = Wv; scales = Sv; biases = Bv; Y = Yv; n0 = g_n0 - p.q_dim - p.kv_dim; N = p.kv_dim; w_sh = p.w_sh_v;
    }

    uint K = p.K, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = n0 + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[8 * 128];
    uint rx = tid >> 3u, cx = (tid & 7u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; g += 2u) {
        half d0, d1, b0, b1;
        gl_rd_bf16_2_fc(scales, gb + g, d0, d1);
        gl_rd_bf16_2_fc(biases, gb + g, b0, b1);
        uint2 qa0 = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, w_sh);
        uint2 qa1 = gl_ld_u32x2_fc(W, wb + (g + 1u) * 8u + cc * 2u, w_sh);
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 128u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 128u, x_off_local, fc, Xm);
        gl_mma8_magic(qa0, d0, b0, Xm, mc);
        gl_load_xm_sb_h(sb, 128u, 64u + x_off_local, fc, Xm);
        gl_mma8_magic(qa1, d1, b1, Xm, mc);
    }
    if (row < N) {
        if (fc < T)      Y[ulong(fc) * N + row]      = mc.thread_elements()[0];
        if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = mc.thread_elements()[1];
    }
}

kernel void glimmer_affine4_qkvg_t16_n16_2sg_sb_h(
    device float *Yq [[buffer(0)]],
    device float *Yk [[buffer(1)]],
    device float *Yv [[buffer(2)]],
    device float *Yg [[buffer(3)]],
    device const uint *Wq [[buffer(4)]],
    device const uchar *Sq [[buffer(5)]],
    device const uchar *Bq [[buffer(6)]],
    device const uint *Wk [[buffer(7)]],
    device const uchar *Sk [[buffer(8)]],
    device const uchar *Bk [[buffer(9)]],
    device const uint *Wv [[buffer(10)]],
    device const uchar *Sv [[buffer(11)]],
    device const uchar *Bv [[buffer(12)]],
    device const uint *Wg [[buffer(13)]],
    device const uchar *Sg [[buffer(14)]],
    device const uchar *Bg [[buffer(15)]],
    device const half *Xh [[buffer(16)]],
    constant glimmer_qkvg_params_t &p [[buffer(17)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint g_n0 = tg * 16u;
    if (g_n0 >= (p.q_dim + p.kv_dim) * 2u) return;
    device const uint *W = Wg;
    device const uchar *scales = Sg;
    device const uchar *biases = Bg;
    device float *Y = Yg;
    uint n0 = g_n0 - p.q_dim - p.kv_dim * 2u;
    uint N = p.q_dim;
    uint w_sh = p.w_sh_g;
    if (g_n0 < p.q_dim) {
        W = Wq; scales = Sq; biases = Bq; Y = Yq; n0 = g_n0; N = p.q_dim; w_sh = p.w_sh_q;
    } else if (g_n0 < p.q_dim + p.kv_dim) {
        W = Wk; scales = Sk; biases = Bk; Y = Yk; n0 = g_n0 - p.q_dim; N = p.kv_dim; w_sh = p.w_sh_k;
    } else if (g_n0 < p.q_dim + p.kv_dim * 2u) {
        W = Wv; scales = Sv; biases = Bv; Y = Yv; n0 = g_n0 - p.q_dim - p.kv_dim; N = p.kv_dim; w_sh = p.w_sh_v;
    }

    uint K = p.K, T = p.T;
    uint ng = K >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = n0 + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * ng;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[16 * 64];
    uint rx = tid >> 2u, cx = (tid & 3u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        half d = gl_read_scalar_h_fc(scales, gb + g, p.scale_dtype);
        half b = gl_read_scalar_h_fc(biases, gb + g, p.scale_dtype);
        uint2 qu = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, w_sh);
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc0);
        gl_load_xm_sb_h(sb, 64u, x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc1);
    }
    if (row < N) {
        if (fc < T)           Y[ulong(fc) * N + row]           = mc0.thread_elements()[0];
        if (fc + 1u < T)      Y[ulong(fc + 1u) * N + row]      = mc0.thread_elements()[1];
        if (8u + fc < T)      Y[ulong(8u + fc) * N + row]      = mc1.thread_elements()[0];
        if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = mc1.thread_elements()[1];
    }
}

kernel void glimmer_fq4_n16_2sg_sb_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * n_groups;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[8 * 64];
    uint rx = tid >> 3u, cx = (tid & 7u) * 8u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        uint gi = g / gs_chunks;
        uint2 qu = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, p.w_shift);
        half d = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)scales)[gb + gi])
                                   : as_type<half>(ld_u16_unaligned(scales + (gb + gi) * 2u));
        half b = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)offsets)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(offsets + (gb + gi) * 2u))) * d;
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc);
    }
    if (row < N) {
        if (p.add_res) {
            if (fc < T)      Y[ulong(fc) * N + row]      += mc.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] += mc.thread_elements()[1];
        } else {
            if (fc < T)      Y[ulong(fc) * N + row]      = mc.thread_elements()[0];
            if (fc + 1u < T) Y[ulong(fc + 1u) * N + row] = mc.thread_elements()[1];
        }
    }
}

kernel void glimmer_fq4_n16_2sg_sb_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *og [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *ou [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg_i * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * n_groups;
    simdgroup_float8x8 mg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[8 * 64];
    uint rx = tid >> 3u, cx = (tid & 7u) * 8u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        uint gi = g / gs_chunks;
        uint2 qg = gl_ld_u32x2_fc(Wg, wb + g * 8u + cc * 2u, p.w_shift_g);
        uint2 qu = gl_ld_u32x2_fc(Wu, wb + g * 8u + cc * 2u, p.w_shift_u);
        half dg = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)sg)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(sg + (gb + gi) * 2u));
        half bgv = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)og)[gb + gi])
                                      : as_type<half>(ld_u16_unaligned(og + (gb + gi) * 2u))) * dg;
        half du = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)su)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(su + (gb + gi) * 2u));
        half buv = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)ou)[gb + gi])
                                      : as_type<half>(ld_u16_unaligned(ou + (gb + gi) * 2u))) * du;
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_mma8_magic(qg, dg, bgv, Xm, mg);
        gl_mma8_magic(qu, du, buv, Xm, mu);
    }
    if (row < N) {
        float g0 = mg.thread_elements()[0], g1 = mg.thread_elements()[1];
        float u0 = mu.thread_elements()[0], u1 = mu.thread_elements()[1];
        if (fc < T)      OutH[ulong(fc) * N + row]      = half((g0 / (1.0f + exp(-g0))) * u0);
        if (fc + 1u < T) OutH[ulong(fc + 1u) * N + row] = half((g1 / (1.0f + exp(-g1))) * u1);
    }
}

kernel void glimmer_fq4_t16_n16_2sg_sb_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *offsets [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_fq4_params_t &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * n_groups;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[16 * 64];
    uint rx = tid >> 2u, cx = (tid & 3u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        uint gi = g / gs_chunks;
        uint2 qu = gl_ld_u32x2_fc(W, wb + g * 8u + cc * 2u, p.w_shift);
        half d = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)scales)[gb + gi])
                                   : as_type<half>(ld_u16_unaligned(scales + (gb + gi) * 2u));
        half b = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)offsets)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(offsets + (gb + gi) * 2u))) * d;
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc0);
        gl_load_xm_sb_h(sb, 64u, x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qu, d, b, Xm, mc1);
    }
    if (row < N) {
        if (p.add_res) {
            if (fc < T)           Y[ulong(fc) * N + row]           += mc0.thread_elements()[0];
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + row]      += mc0.thread_elements()[1];
            if (8u + fc < T)      Y[ulong(8u + fc) * N + row]      += mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] += mc1.thread_elements()[1];
        } else {
            if (fc < T)           Y[ulong(fc) * N + row]           = mc0.thread_elements()[0];
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + row]      = mc0.thread_elements()[1];
            if (8u + fc < T)      Y[ulong(8u + fc) * N + row]      = mc1.thread_elements()[0];
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + row] = mc1.thread_elements()[1];
        }
    }
}

kernel void glimmer_fq4_t16_n16_2sg_sb_swiglu_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *og [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *ou [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg_i [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, n_groups = K / p.group_size, gs_chunks = p.group_size >> 6u, pc = K >> 3u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane), cc = fc >> 1u;
    uint row = tg * 16u + sg_i * 8u + fr, ir = min(row, N - 1u);
    ulong wb = ulong(ir) * pc, gb = ulong(ir) * n_groups;
    simdgroup_float8x8 mg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    threadgroup half sb[16 * 64];
    uint rx = tid >> 2u, cx = (tid & 3u) * 16u;
    bool tok_ok = (rx < T);
    for (uint g = 0u; g < ng; ++g) {
        uint gi = g / gs_chunks;
        uint2 qg = gl_ld_u32x2_fc(Wg, wb + g * 8u + cc * 2u, p.w_shift_g);
        uint2 qu = gl_ld_u32x2_fc(Wu, wb + g * 8u + cc * 2u, p.w_shift_u);
        half dg = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)sg)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(sg + (gb + gi) * 2u));
        half bgv = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)og)[gb + gi])
                                      : as_type<half>(ld_u16_unaligned(og + (gb + gi) * 2u))) * dg;
        half du = FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)su)[gb + gi])
                                    : as_type<half>(ld_u16_unaligned(su + (gb + gi) * 2u));
        half buv = (FC_ALIGNED_BF16_S ? as_type<half>(((device const ushort *)ou)[gb + gi])
                                      : as_type<half>(ld_u16_unaligned(ou + (gb + gi) * 2u))) * du;
        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (tok_ok) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(rx) * K + g * 64u + cx);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *sp = (threadgroup half4 *)(sb + rx * 64u + cx);
        sp[0] = x0; sp[1] = x1; sp[2] = x2; sp[3] = x3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_sb_h(sb, 64u, x_off_local, fc, Xm);
        gl_mma8_magic(qg, dg, bgv, Xm, mg0);
        gl_mma8_magic(qu, du, buv, Xm, mu0);
        gl_load_xm_sb_h(sb, 64u, x_off_local, 8u + fc, Xm);
        gl_mma8_magic(qg, dg, bgv, Xm, mg1);
        gl_mma8_magic(qu, du, buv, Xm, mu1);
    }
    if (row < N) {
        float g0 = mg0.thread_elements()[0], g1 = mg0.thread_elements()[1];
        float g2 = mg1.thread_elements()[0], g3 = mg1.thread_elements()[1];
        float u0 = mu0.thread_elements()[0], u1 = mu0.thread_elements()[1];
        float u2 = mu1.thread_elements()[0], u3 = mu1.thread_elements()[1];
        if (fc < T)           OutH[ulong(fc) * N + row]           = half((g0 / (1.0f + exp(-g0))) * u0);
        if (fc + 1u < T)      OutH[ulong(fc + 1u) * N + row]      = half((g1 / (1.0f + exp(-g1))) * u1);
        if (8u + fc < T)      OutH[ulong(8u + fc) * N + row]      = half((g2 / (1.0f + exp(-g2))) * u2);
        if (8u + fc + 1u < T) OutH[ulong(8u + fc + 1u) * N + row] = half((g3 / (1.0f + exp(-g3))) * u3);
    }
}

kernel void glimmer_dense_regmma_t16_ks4_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const half *Xh [[buffer(2)]],
    constant glimmer_dense_params_t &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint K = p.K, N = p.N, T = p.T;
    uint ng = K >> 6u, K32 = K >> 1u;
    ushort fr = gl_mma_fm(lane), fc = gl_mma_fn(lane);
    uint r0 = tg * 8u + fr, ir0 = min(r0, N - 1u);
    ulong wb0 = ulong(ir0) * K32;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint x_off_local = (fr >> 1u) * 16u + (fr & 1u) * 4u;
    uint g_per = ng >> 2u, g0 = sg * g_per, g1 = (sg == 3u) ? ng : (g0 + g_per);
    for (uint g = g0; g < g1; ++g) {
        uint ko = g * 64u;
        uint wo = (ko >> 1u) + (fc >> 1u) * 8u;
        uint4 ua0 = uint4(W[wb0 + wo + 0u], W[wb0 + wo + 1u], W[wb0 + wo + 2u], W[wb0 + wo + 3u]);
        uint4 ua1 = uint4(W[wb0 + wo + 4u], W[wb0 + wo + 5u], W[wb0 + wo + 6u], W[wb0 + wo + 7u]);
        simdgroup_half8x8 Xm[8];
        gl_load_xm_dev_h(Xh, K, T, ko + x_off_local, fc, Xm);
        gl_bf16_mma8(ua0, ua1, Xm, mc0);
        gl_load_xm_dev_h(Xh, K, T, ko + x_off_local, 8u + fc, Xm);
        gl_bf16_mma8(ua0, ua1, Xm, mc1);
    }
    threadgroup float red[2 * 4 * 64];
    red[(0u * 4u + sg) * 64u + lane * 2u + 0u] = mc0.thread_elements()[0];
    red[(0u * 4u + sg) * 64u + lane * 2u + 1u] = mc0.thread_elements()[1];
    red[(1u * 4u + sg) * 64u + lane * 2u + 0u] = mc1.thread_elements()[0];
    red[(1u * 4u + sg) * 64u + lane * 2u + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && r0 < N) {
        uint idx = lane * 2u;
        float o0 = red[idx] + red[idx + 64u] + red[idx + 128u] + red[idx + 192u];
        float o1 = red[idx + 1u] + red[idx + 65u] + red[idx + 129u] + red[idx + 193u];
        float o2 = red[256u + idx] + red[256u + idx + 64u] + red[256u + idx + 128u] + red[256u + idx + 192u];
        float o3 = red[256u + idx + 1u] + red[256u + idx + 65u] + red[256u + idx + 129u] + red[256u + idx + 193u];
        if (p.add_res) {
            if (fc < T)           Y[ulong(fc) * N + r0]           += o0;
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + r0]      += o1;
            if (8u + fc < T)      Y[ulong(8u + fc) * N + r0]      += o2;
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + r0] += o3;
        } else {
            if (fc < T)           Y[ulong(fc) * N + r0]           = o0;
            if (fc + 1u < T)      Y[ulong(fc + 1u) * N + r0]      = o1;
            if (8u + fc < T)      Y[ulong(8u + fc) * N + r0]      = o2;
            if (8u + fc + 1u < T) Y[ulong(8u + fc + 1u) * N + r0] = o3;
        }
    }
}

inline void gl_af4_deq16_k32(
    device const uint *W, device const uchar *scales, device const uchar *biases,
    ulong wb, ulong gb, uint b, uint hi_w, uint w_shift, uint scale_dtype, thread half wv[16])
{
    ulong g = gb + (b >> 1u);
    half d = gl_read_scalar_h_fc(scales, g, scale_dtype);
    half mn = gl_read_scalar_h_fc(biases, g, scale_dtype);
    uint2 qu = gl_ld_u32x2_fc(W, wb + b * 4u + hi_w * 2u, w_shift);
    half4 v0 = gl_deq_magic_lo(qu.x, d, mn), v1 = gl_deq_magic_hi(qu.x, d, mn);
    half4 v2 = gl_deq_magic_lo(qu.y, d, mn), v3 = gl_deq_magic_hi(qu.y, d, mn);
    wv[0] = v0.x; wv[1] = v0.y; wv[2] = v0.z; wv[3] = v0.w;
    wv[4] = v1.x; wv[5] = v1.y; wv[6] = v1.z; wv[7] = v1.w;
    wv[8] = v2.x; wv[9] = v2.y; wv[10] = v2.z; wv[11] = v2.w;
    wv[12] = v3.x; wv[13] = v3.y; wv[14] = v3.z; wv[15] = v3.w;
}

kernel void glimmer_affine4_gemm_swz_64x64_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint k_st = p.K_stride ? p.K_stride : K;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint nb = K >> 5u, ng_st = k_st >> 6u, pc_st = k_st >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc_st, gb = ulong(row_g) * ng_st;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        gl_af4_deq16_k32(W, scales, biases, wb, gb, b, hi_w, p.w_shift, p.scale_dtype, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1];
        }
        if (ok1) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g1) * K + b * 32u + q_x * 8u);
            x1a = xp[0]; x1b = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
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
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }
    if (p.add_res == 0u && m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32u;
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint lm = idx >> 6u, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) {
                    float v = sc[idx];
                    if (p.add_res) Y[ulong(gm) * N + gn] += v;
                    else Y[ulong(gm) * N + gn] = v;
                }
            }
        }
    }
}

kernel void glimmer_affine4_gemm_swz_64x32_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint k_st = p.K_stride ? p.K_stride : K;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 32u;
    uint nb = K >> 5u, ng_st = k_st >> 6u, pc_st = k_st >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0;
    bool ok0 = (tok_g0 < M);
    uint im_x0 = r_x0 >> 3u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 4u + im_x0;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc_st, gb = ulong(row_g) * ng_st;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        gl_af4_deq16_k32(W, scales, biases, wb, gb, b, hi_w, p.w_shift, p.scale_dtype, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 2u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 4u * 64u;
        }
    }
    if (p.add_res == 0u && m0 + 32u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 16u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (sgr * 16u + j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint lm = idx >> 6u, ln = idx & 63u;
            uint gm = m0 + lm, gn = n0 + ln;
            if (gm < M && gn < N) {
                float v = sc[idx];
                if (p.add_res) Y[ulong(gm) * N + gn] += v;
                else Y[ulong(gm) * N + gn] = v;
            }
        }
    }
}

kernel void glimmer_affine4_gemm_swz_64x16_h(
    device float *Y [[buffer(0)]],
    device const uint *W [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const uchar *biases [[buffer(3)]],
    device const half *Xh [[buffer(4)]],
    constant glimmer_affine_params_t &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint k_st = p.K_stride ? p.K_stride : K;
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 16u;
    uint nb = K >> 5u, ng_st = k_st >> 6u, pc_st = k_st >> 3u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 3u, q_x = tid & 7u;
    uint tok_g0 = m0 + r_x0;
    bool ok0 = (tok_g0 < M);
    uint im_x0 = r_x0 >> 3u, ly_x = r_x0 & 7u;

    simdgroup_float8x8 mc[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc_st, gb = ulong(row_g) * ng_st;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        gl_af4_deq16_k32(W, scales, biases, wb, gb, b, hi_w, p.w_shift, p.scale_dtype, wv);
        half4 xv = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 4u);
            xv = xp[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        uint ik_x = q_x >> 1u, half4_slot = q_x & 1u;
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + (ik_x * 2u + im_x0) * 64u + ly_x * 8u + half4_slot * 4u);
        sb0[0] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + simd * 2u * 64u;
        threadgroup const half *lsmb = sb;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[2], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(ma[0], lsma + 0u * 64u, 8, 0, false);
            simdgroup_load(ma[1], lsma + 1u * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(mb[0], lsmb + 0u * 64u, 8, 0, false);
            simdgroup_load(mb[1], lsmb + 1u * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(mc[j * 2u + 0u], mb[j], ma[0], mc[j * 2u + 0u]);
                simdgroup_multiply_accumulate(mc[j * 2u + 1u], mb[j], ma[1], mc[j * 2u + 1u]);
            }
            lsma += 8u * 64u; lsmb += 2u * 64u;
        }
    }
    if (p.add_res == 0u && m0 + 16u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0) * N + (n0 + simd * 16u);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[j * 2u + 0u], C + ulong(j * 8u) * N + 0u, N, 0, false);
            simdgroup_store(mc[j * 2u + 1u], C + ulong(j * 8u) * N + 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[j * 2u + 0u], sc + (j * 8u) * 64u + simd * 16u + 0u, 64, 0, false);
            simdgroup_store(mc[j * 2u + 1u], sc + (j * 8u) * 64u + simd * 16u + 8u, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
            uint lm = idx >> 6u, ln = idx & 63u;
            uint gm = m0 + lm, gn = n0 + ln;
            if (gm < M && gn < N) {
                float v = sc[idx];
                if (p.add_res) Y[ulong(gm) * N + gn] += v;
                else Y[ulong(gm) * N + gn] = v;
            }
        }
    }
}

kernel void glimmer_affine4_qkvg_swz_64x64_h(
    device float *Yq [[buffer(0)]],
    device float *Yk [[buffer(1)]],
    device float *Yv [[buffer(2)]],
    device float *Yg [[buffer(3)]],
    device const uint *Wq [[buffer(4)]],
    device const uchar *Sq [[buffer(5)]],
    device const uchar *Bq [[buffer(6)]],
    device const uint *Wk [[buffer(7)]],
    device const uchar *Sk [[buffer(8)]],
    device const uchar *Bk [[buffer(9)]],
    device const uint *Wv [[buffer(10)]],
    device const uchar *Sv [[buffer(11)]],
    device const uchar *Bv [[buffer(12)]],
    device const uint *Wg [[buffer(13)]],
    device const uchar *Sg [[buffer(14)]],
    device const uchar *Bg [[buffer(15)]],
    device const half *Xh [[buffer(16)]],
    constant glimmer_qkvg_params_t &p [[buffer(17)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint g_n0 = tgpig.x * 64u;
    if (g_n0 >= (p.q_dim + p.kv_dim) * 2u) return;
    device const uint *W = Wg;
    device const uchar *scales = Sg;
    device const uchar *biases = Bg;
    device float *Y = Yg;
    uint n0 = g_n0 - p.q_dim - p.kv_dim * 2u;
    uint N = p.q_dim;
    uint w_sh = p.w_sh_g;
    if (g_n0 < p.q_dim) {
        W = Wq; scales = Sq; biases = Bq; Y = Yq; n0 = g_n0; N = p.q_dim; w_sh = p.w_sh_q;
    } else if (g_n0 < p.q_dim + p.kv_dim) {
        W = Wk; scales = Sk; biases = Bk; Y = Yk; n0 = g_n0 - p.q_dim; N = p.kv_dim; w_sh = p.w_sh_k;
    } else if (g_n0 < p.q_dim + p.kv_dim * 2u) {
        W = Wv; scales = Sv; biases = Bv; Y = Yv; n0 = g_n0 - p.q_dim - p.kv_dim; N = p.kv_dim; w_sh = p.w_sh_v;
    }

    uint K = p.K, M = p.T;
    uint m0 = tgpig.y * 64u;
    uint nb = K >> 5u, ng = K >> 6u, pc = K >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc, gb = ulong(row_g) * ng;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        gl_af4_deq16_k32(W, scales, biases, wb, gb, b, hi_w, w_sh, p.scale_dtype, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1];
        }
        if (ok1) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g1) * K + b * 32u + q_x * 8u);
            x1a = xp[0]; x1b = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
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
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }
    if (m0 + 64u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 32u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint base_m = m0 + half_m * 32u;
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint lm = idx >> 6u, ln = idx & 63u;
                uint gm = base_m + lm, gn = n0 + ln;
                if (gm < M && gn < N) Y[ulong(gm) * N + gn] = sc[idx];
            }
        }
    }
}

kernel void glimmer_affine4_qkvg_swz_64x32_h(
    device float *Yq [[buffer(0)]],
    device float *Yk [[buffer(1)]],
    device float *Yv [[buffer(2)]],
    device float *Yg [[buffer(3)]],
    device const uint *Wq [[buffer(4)]],
    device const uchar *Sq [[buffer(5)]],
    device const uchar *Bq [[buffer(6)]],
    device const uint *Wk [[buffer(7)]],
    device const uchar *Sk [[buffer(8)]],
    device const uchar *Bk [[buffer(9)]],
    device const uint *Wv [[buffer(10)]],
    device const uchar *Sv [[buffer(11)]],
    device const uchar *Bv [[buffer(12)]],
    device const uint *Wg [[buffer(13)]],
    device const uchar *Sg [[buffer(14)]],
    device const uchar *Bg [[buffer(15)]],
    device const half *Xh [[buffer(16)]],
    constant glimmer_qkvg_params_t &p [[buffer(17)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint g_n0 = tgpig.x * 64u;
    if (g_n0 >= (p.q_dim + p.kv_dim) * 2u) return;
    device const uint *W = Wg;
    device const uchar *scales = Sg;
    device const uchar *biases = Bg;
    device float *Y = Yg;
    uint n0 = g_n0 - p.q_dim - p.kv_dim * 2u;
    uint N = p.q_dim;
    uint w_sh = p.w_sh_g;
    if (g_n0 < p.q_dim) {
        W = Wq; scales = Sq; biases = Bq; Y = Yq; n0 = g_n0; N = p.q_dim; w_sh = p.w_sh_q;
    } else if (g_n0 < p.q_dim + p.kv_dim) {
        W = Wk; scales = Sk; biases = Bk; Y = Yk; n0 = g_n0 - p.q_dim; N = p.kv_dim; w_sh = p.w_sh_k;
    } else if (g_n0 < p.q_dim + p.kv_dim * 2u) {
        W = Wv; scales = Sv; biases = Bv; Y = Yv; n0 = g_n0 - p.q_dim - p.kv_dim; N = p.kv_dim; w_sh = p.w_sh_v;
    }

    uint K = p.K, M = p.T;
    uint m0 = tgpig.y * 32u;
    uint nb = K >> 5u, ng = K >> 6u, pc = K >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0;
    bool ok0 = (tok_g0 < M);
    uint im_x0 = r_x0 >> 3u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 4u + im_x0;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc, gb = ulong(row_g) * ng;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        gl_af4_deq16_k32(W, scales, biases, wb, gb, b, hi_w, w_sh, p.scale_dtype, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 2u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 4u * 64u;
        }
    }
    if (m0 + 32u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0 + sgr * 16u) * N + (n0 + sgc * 32u);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], C + ulong(j * 8u) * N + i * 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (sgr * 16u + j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint lm = idx >> 6u, ln = idx & 63u;
            uint gm = m0 + lm, gn = n0 + ln;
            if (gm < M && gn < N) Y[ulong(gm) * N + gn] = sc[idx];
        }
    }
}

kernel void glimmer_affine4_qkvg_swz_64x16_h(
    device float *Yq [[buffer(0)]],
    device float *Yk [[buffer(1)]],
    device float *Yv [[buffer(2)]],
    device float *Yg [[buffer(3)]],
    device const uint *Wq [[buffer(4)]],
    device const uchar *Sq [[buffer(5)]],
    device const uchar *Bq [[buffer(6)]],
    device const uint *Wk [[buffer(7)]],
    device const uchar *Sk [[buffer(8)]],
    device const uchar *Bk [[buffer(9)]],
    device const uint *Wv [[buffer(10)]],
    device const uchar *Sv [[buffer(11)]],
    device const uchar *Bv [[buffer(12)]],
    device const uint *Wg [[buffer(13)]],
    device const uchar *Sg [[buffer(14)]],
    device const uchar *Bg [[buffer(15)]],
    device const half *Xh [[buffer(16)]],
    constant glimmer_qkvg_params_t &p [[buffer(17)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint g_n0 = tgpig.x * 64u;
    if (g_n0 >= (p.q_dim + p.kv_dim) * 2u) return;
    device const uint *W = Wg;
    device const uchar *scales = Sg;
    device const uchar *biases = Bg;
    device float *Y = Yg;
    uint n0 = g_n0 - p.q_dim - p.kv_dim * 2u;
    uint N = p.q_dim;
    uint w_sh = p.w_sh_g;
    if (g_n0 < p.q_dim) {
        W = Wq; scales = Sq; biases = Bq; Y = Yq; n0 = g_n0; N = p.q_dim; w_sh = p.w_sh_q;
    } else if (g_n0 < p.q_dim + p.kv_dim) {
        W = Wk; scales = Sk; biases = Bk; Y = Yk; n0 = g_n0 - p.q_dim; N = p.kv_dim; w_sh = p.w_sh_k;
    } else if (g_n0 < p.q_dim + p.kv_dim * 2u) {
        W = Wv; scales = Sv; biases = Bv; Y = Yv; n0 = g_n0 - p.q_dim - p.kv_dim; N = p.kv_dim; w_sh = p.w_sh_v;
    }

    uint K = p.K, M = p.T;
    uint m0 = tgpig.y * 16u;
    uint nb = K >> 5u, ng = K >> 6u, pc = K >> 3u;
    uint r_w = tid >> 1u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 3u, q_x = tid & 7u;
    uint tok_g0 = m0 + r_x0;
    bool ok0 = (tok_g0 < M);
    uint im_x0 = r_x0 >> 3u, ly_x = r_x0 & 7u;

    simdgroup_float8x8 mc[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc, gb = ulong(row_g) * ng;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        gl_af4_deq16_k32(W, scales, biases, wb, gb, b, hi_w, w_sh, p.scale_dtype, wv);
        half4 xv = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 4u);
            xv = xp[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        uint ik_x = q_x >> 1u, half4_slot = q_x & 1u;
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + (ik_x * 2u + im_x0) * 64u + ly_x * 8u + half4_slot * 4u);
        sb0[0] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + simd * 2u * 64u;
        threadgroup const half *lsmb = sb;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[2], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(ma[0], lsma + 0u * 64u, 8, 0, false);
            simdgroup_load(ma[1], lsma + 1u * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(mb[0], lsmb + 0u * 64u, 8, 0, false);
            simdgroup_load(mb[1], lsmb + 1u * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(mc[j * 2u + 0u], mb[j], ma[0], mc[j * 2u + 0u]);
                simdgroup_multiply_accumulate(mc[j * 2u + 1u], mb[j], ma[1], mc[j * 2u + 1u]);
            }
            lsma += 8u * 64u; lsmb += 2u * 64u;
        }
    }
    if (m0 + 16u <= M && n0 + 64u <= N) {
        device float *C = Y + ulong(m0) * N + (n0 + simd * 16u);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[j * 2u + 0u], C + ulong(j * 8u) * N + 0u, N, 0, false);
            simdgroup_store(mc[j * 2u + 1u], C + ulong(j * 8u) * N + 8u, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[j * 2u + 0u], sc + (j * 8u) * 64u + simd * 16u + 0u, 64, 0, false);
            simdgroup_store(mc[j * 2u + 1u], sc + (j * 8u) * 64u + simd * 16u + 8u, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
            uint lm = idx >> 6u, ln = idx & 63u;
            uint gm = m0 + lm, gn = n0 + ln;
            if (gm < M && gn < N) Y[ulong(gm) * N + gn] = sc[idx];
        }
    }
}

kernel void glimmer_affine4_swiglu_swz_32x64_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint n0 = tgpig.x * 32u, m0 = tgpig.y * 64u;
    uint nb = K >> 5u, ng = K >> 6u, pc = K >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = (tid >> 1u) & 31u, is_u = tid >> 6u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = (is_u * 4u) + (r_w >> 3u), lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc, gb = ulong(row_g) * ng;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        if (is_u == 0u) gl_af4_deq16_k32(Wg, sg, bg, wb, gb, b, hi_w, p.w_shift_g, p.scale_dtype, wv);
        else            gl_af4_deq16_k32(Wu, su, bu, wb, gb, b, hi_w, p.w_shift_u, p.scale_dtype, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1];
        }
        if (ok1) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g1) * K + b * 32u + q_x * 8u);
            x1a = xp[0]; x1b = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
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
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }
    threadgroup float *sc = (threadgroup float *)smem;
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg_tok = half_m ? tok_g1 : tok_g0;
        if (tg_tok < M) {
            uint c0 = q_x * 8u;
            if (n0 + c0 + 8u <= N) {
                threadgroup const float4 *gp = (threadgroup const float4 *)(sc + r_x0 * 64u + c0);
                threadgroup const float4 *up = (threadgroup const float4 *)(sc + r_x0 * 64u + 32u + c0);
                device half4 *yp = (device half4 *)(OutH + ulong(tg_tok) * N + n0 + c0);
                float4 g0 = gp[0], g1 = gp[1], u0 = up[0], u1 = up[1];
                yp[0] = half4((g0 / (1.0f + exp(-g0))) * u0);
                yp[1] = half4((g1 / (1.0f + exp(-g1))) * u1);
            } else {
                for (uint dc = 0u; dc < 8u; ++dc) {
                    if (n0 + c0 + dc < N) {
                        float gv = sc[r_x0 * 64u + c0 + dc];
                        float uv = sc[r_x0 * 64u + 32u + c0 + dc];
                        OutH[ulong(tg_tok) * N + n0 + c0 + dc] = half((gv / (1.0f + exp(-gv))) * uv);
                    }
                }
            }
        }
    }
}

kernel void glimmer_affine4_swiglu_swz_32x32_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint n0 = tgpig.x * 32u, m0 = tgpig.y * 32u;
    uint nb = K >> 5u, ng = K >> 6u, pc = K >> 3u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = (tid >> 1u) & 31u, is_u = tid >> 6u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = (is_u * 4u) + (r_w >> 3u), lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0;
    bool ok0 = (tok_g0 < M);
    uint im_x0 = r_x0 >> 3u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 4u + im_x0;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc, gb = ulong(row_g) * ng;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        if (is_u == 0u) gl_af4_deq16_k32(Wg, sg, bg, wb, gb, b, hi_w, p.w_shift_g, p.scale_dtype, wv);
        else            gl_af4_deq16_k32(Wu, su, bu, wb, gb, b, hi_w, p.w_shift_u, p.scale_dtype, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = xp[0]; x0b = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 2u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 4u * 64u;
        }
    }
    threadgroup float *sc = (threadgroup float *)smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (sgr * 16u + j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ok0) {
        uint c0 = q_x * 8u;
        if (n0 + c0 + 8u <= N) {
            threadgroup const float4 *gp = (threadgroup const float4 *)(sc + r_x0 * 64u + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(sc + r_x0 * 64u + 32u + c0);
            device half4 *yp = (device half4 *)(OutH + ulong(tok_g0) * N + n0 + c0);
            float4 g0 = gp[0], g1 = gp[1], u0 = up[0], u1 = up[1];
            yp[0] = half4((g0 / (1.0f + exp(-g0))) * u0);
            yp[1] = half4((g1 / (1.0f + exp(-g1))) * u1);
        } else {
            for (uint dc = 0u; dc < 8u; ++dc) {
                if (n0 + c0 + dc < N) {
                    float gv = sc[r_x0 * 64u + c0 + dc];
                    float uv = sc[r_x0 * 64u + 32u + c0 + dc];
                    OutH[ulong(tok_g0) * N + n0 + c0 + dc] = half((gv / (1.0f + exp(-gv))) * uv);
                }
            }
        }
    }
}

kernel void glimmer_affine4_swiglu_swz_32x16_h(
    device half *OutH [[buffer(0)]],
    device const uint *Wg [[buffer(1)]],
    device const uchar *sg [[buffer(2)]],
    device const uchar *bg [[buffer(3)]],
    device const uint *Wu [[buffer(4)]],
    device const uchar *su [[buffer(5)]],
    device const uchar *bu [[buffer(6)]],
    device const half *Xh [[buffer(7)]],
    constant glimmer_fused_swiglu_params_t &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint K = p.K, N = p.N, M = p.T;
    uint n0 = tgpig.x * 32u, m0 = tgpig.y * 16u;
    uint nb = K >> 5u, ng = K >> 6u, pc = K >> 3u;
    uint r_w = (tid >> 1u) & 31u, is_u = tid >> 6u, hi_w = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = (is_u * 4u) + (r_w >> 3u), lx_w = r_w & 7u;
    uint r_x0 = tid >> 3u, q_x = tid & 7u;
    uint tok_g0 = m0 + r_x0;
    bool ok0 = (tok_g0 < M);
    uint im_x0 = r_x0 >> 3u, ly_x = r_x0 & 7u;

    simdgroup_float8x8 mc[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096u);

    ulong wb = ulong(row_g) * pc, gb = ulong(row_g) * ng;
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        if (is_u == 0u) gl_af4_deq16_k32(Wg, sg, bg, wb, gb, b, hi_w, p.w_shift_g, p.scale_dtype, wv);
        else            gl_af4_deq16_k32(Wu, su, bu, wb, gb, b, hi_w, p.w_shift_u, p.scale_dtype, wv);
        half4 xv = half4(0.0h);
        if (ok0) {
            device const half4 *xp = (device const half4 *)(Xh + ulong(tok_g0) * K + b * 32u + q_x * 4u);
            xv = xp[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_w * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        uint ik_x = q_x >> 1u, half4_slot = q_x & 1u;
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + (ik_x * 2u + im_x0) * 64u + ly_x * 8u + half4_slot * 4u);
        sb0[0] = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + simd * 2u * 64u;
        threadgroup const half *lsmb = sb;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[2], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(ma[0], lsma + 0u * 64u, 8, 0, false);
            simdgroup_load(ma[1], lsma + 1u * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(mb[0], lsmb + 0u * 64u, 8, 0, false);
            simdgroup_load(mb[1], lsmb + 1u * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(mc[j * 2u + 0u], mb[j], ma[0], mc[j * 2u + 0u]);
                simdgroup_multiply_accumulate(mc[j * 2u + 1u], mb[j], ma[1], mc[j * 2u + 1u]);
            }
            lsma += 8u * 64u; lsmb += 2u * 64u;
        }
    }
    threadgroup float *sc = (threadgroup float *)smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        simdgroup_store(mc[j * 2u + 0u], sc + (j * 8u) * 64u + simd * 16u + 0u, 64, 0, false);
        simdgroup_store(mc[j * 2u + 1u], sc + (j * 8u) * 64u + simd * 16u + 8u, 64, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ok0) {
        uint c0 = q_x * 4u;
        if (n0 + c0 + 4u <= N) {
            float4 g0 = *(threadgroup const float4 *)(sc + r_x0 * 64u + c0);
            float4 u0 = *(threadgroup const float4 *)(sc + r_x0 * 64u + 32u + c0);
            *(device half4 *)(OutH + ulong(tok_g0) * N + n0 + c0) = half4((g0 / (1.0f + exp(-g0))) * u0);
        } else {
            for (uint dc = 0u; dc < 4u; ++dc) {
                if (n0 + c0 + dc < N) {
                    float gv = sc[r_x0 * 64u + c0 + dc];
                    float uv = sc[r_x0 * 64u + 32u + c0 + dc];
                    OutH[ulong(tok_g0) * N + n0 + c0 + dc] = half((gv / (1.0f + exp(-gv))) * uv);
                }
            }
        }
    }
}

#if __METAL_VERSION__ >= 320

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

struct MGKvDesc {
    device bfloat *kc;
    device bfloat *vc;
    uint is_sliding;
    uint pad;
};

inline uint mg_tag_pos(uint lane, uint pos) { return (lane << 24) | (pos & 0x00FFFFFFu); }
inline uint mg_untag_lane(uint tagged) { return tagged >> 24; }
inline uint mg_untag_pos(uint tagged) { return tagged & 0x00FFFFFFu; }

inline float simd16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float simd8_sum(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline uint64_t t16_k64_flat_idx(uint r, uint k) {
    const uint vec_idx = (k & ~63u) | (((k >> 3) & 1u) << 5) | (((k >> 4) & 3u) << 3) | (((k >> 2) & 1u) << 2) | (r >> 1);
    return (uint64_t(vec_idx) << 3) | uint64_t(((k & 3u) << 1) | (r & 1u));
}

inline void t16_k64_store_bf4(device bfloat *x_t16, uint r, uint col, bfloat4 ob) {
    const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | (r >> 1);
    const uint64_t base = (uint64_t(vec_idx) << 3) | uint64_t(r & 1u);
    x_t16[base + 0u] = ob.x;
    x_t16[base + 2u] = ob.y;
    x_t16[base + 4u] = ob.z;
    x_t16[base + 6u] = ob.w;
}

inline uint64_t t16_k64_flat_idx_m16(uint r, uint k, uint K) {
    return ((r >= 8u) ? (uint64_t(K) << 3) : 0ull) + t16_k64_flat_idx(r & 7u, k);
}

inline void t16_k64_store_bf4_m16(device bfloat *x_t16, uint r, uint col, uint K, bfloat4 ob) {
    device bfloat *dst = (r >= 8u) ? (x_t16 + (uint64_t(K) << 3)) : x_t16;
    t16_k64_store_bf4(dst, r & 7u, col, ob);
}

inline float q4_h4f_raw_dot_u32(uint a, float4 x0, float4 x1) {
    const ushort4 u0 = ushort4(a & 15u, (a >> 4) & 15u, (a >> 8) & 15u, (a >> 12) & 15u) | ushort4(0x6400u);
    const ushort4 u1 = ushort4((a >> 16) & 15u, (a >> 20) & 15u, (a >> 24) & 15u, (a >> 28) & 15u) | ushort4(0x6400u);
    const half4 q0 = as_type<half4>(u0) - half4(1024.0h);
    const half4 q1 = as_type<half4>(u1) - half4(1024.0h);
    return dot(x0, float4(q0)) + dot(x1, float4(q1));
}

kernel void mg_repack_q4_tiles(
    device const uint  *wp_rm     [[buffer(0)]],
    device const half  *ws_rm     [[buffer(1)]],
    device const half  *wo_rm     [[buffer(2)]],
    device uint        *wp_tiled  [[buffer(3)]],
    device half2       *wso_tiled [[buffer(4)]],
    constant MGParams  &p         [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint G = K >> 8;
    const uint g = gid.x;
    const uint nt = gid.y;
    if (g >= G || nt >= (N >> 5)) return;

    const uint k_u32 = K >> 3;
    const uint64_t tile_idx = uint64_t(nt) * uint64_t(G) + uint64_t(g);
    device uint  *dst_wp  = wp_tiled  + tile_idx * 1024ull;
    device half2 *dst_wso = wso_tiled + tile_idx * 32ull;

    for (uint r = simd_id; r < 32u; r += 8u) {
        const uint row = nt * 32u + r;
        dst_wp[r * 32u + simd_lane] =
            wp_rm[uint64_t(row) * uint64_t(k_u32) + (uint64_t(g) << 5) + uint64_t(simd_lane)];
        if (simd_lane == 0u) {
            const uint64_t ng = uint64_t(row) * uint64_t(G) + uint64_t(g);
            const float sc = float(ws_rm[ng]);
            const float off = float(wo_rm[ng]);
            dst_wso[r] = half2(half(sc), half(sc * off));
        }
    }
}

kernel void mg_quant_bf16_q4_gs64_tiles(
    device const bfloat *w_bf16   [[buffer(0)]],
    device uint         *wp_tiled [[buffer(1)]],
    device half2        *wso_gs64 [[buffer(2)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[0];
    const uint K = p.u[1];
    const uint G = K >> 8;
    const uint g = gid.x;
    const uint nt = gid.y;
    if (g >= G || nt >= (N >> 5)) return;

    const uint sub_s = simd_lane >> 3;
    const uint lane8 = simd_lane & 7u;
    const uint64_t tile_idx = uint64_t(nt) * uint64_t(G) + uint64_t(g);
    device uint  *dst_wp  = wp_tiled + tile_idx * 1024ull;
    device half2 *dst_wso = wso_gs64 + tile_idx * 128ull;
    device const bfloat4 *W4 = (device const bfloat4 *)w_bf16;
    const uint64_t k4 = uint64_t(K >> 2);

    for (uint r = simd_id; r < 32u; r += 8u) {
        const uint row = nt * 32u + r;
        const uint col4 = (g << 6) + (sub_s << 4) + (lane8 << 1);
        const float4 v0 = float4(W4[uint64_t(row) * k4 + uint64_t(col4)]);
        const float4 v1 = float4(W4[uint64_t(row) * k4 + uint64_t(col4 + 1u)]);

        float mn = min(min(min(v0.x, v0.y), min(v0.z, v0.w)), min(min(v1.x, v1.y), min(v1.z, v1.w)));
        float mx = max(max(max(v0.x, v0.y), max(v0.z, v0.w)), max(max(v1.x, v1.y), max(v1.z, v1.w)));
        mn = min(mn, simd_shuffle_xor(mn, 4u));
        mn = min(mn, simd_shuffle_xor(mn, 2u));
        mn = min(mn, simd_shuffle_xor(mn, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 4u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));
        mx = max(mx, simd_shuffle_xor(mx, 1u));

        const half h_mn = half(mn);
        const float span = mx - float(h_mn);
        const half h_sc = half((span > 0.0f) ? (span / 15.0f) : 0.0f);
        const float f_mn = float(h_mn);
        const float f_sc = float(h_sc);
        const float inv_sc = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;

        const uint q0 = uint(clamp(rint((v0.x - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q1 = uint(clamp(rint((v0.y - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q2 = uint(clamp(rint((v0.z - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q3 = uint(clamp(rint((v0.w - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q4 = uint(clamp(rint((v1.x - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q5 = uint(clamp(rint((v1.y - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q6 = uint(clamp(rint((v1.z - f_mn) * inv_sc), 0.0f, 15.0f));
        const uint q7 = uint(clamp(rint((v1.w - f_mn) * inv_sc), 0.0f, 15.0f));

        const uint packed = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) |
                            (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
        dst_wp[r * 32u + sub_s * 8u + lane8] = packed;
        if (lane8 == 0u) {
            dst_wso[sub_s * 32u + r] = half2(h_sc, h_mn);
        }
    }
}

kernel void mg_embed_q4(
    device const uint  *tok_ids  [[buffer(0)]],
    device const uchar *w_packed [[buffer(1)]],
    device const half  *w_scale  [[buffer(2)]],
    device const half  *w_offset [[buffer(3)]],
    device float       *out_h    [[buffer(4)]],
    constant MGParams  &p        [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint norm_flag = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    threadgroup float sg_buf[9];
    if (gid >= M) return;

    const uint tok = tok_ids[gid];
    const uint half_h = H >> 1;
    const uint groups = H >> 8;
    const uint64_t p_base = uint64_t(tok) * uint64_t(half_h);
    const uint64_t g_base = uint64_t(tok) * uint64_t(groups);
    const uint64_t o_base = uint64_t(gid) * uint64_t(H);

    float sum_sq = 0.0f;
    for (uint j = tid; j < half_h; j += 256u) {
        const uchar b = w_packed[p_base + j];
        const uint col = j << 1;
        const uint g = col >> 8;
        const float sc = float(w_scale[g_base + g]);
        const float off = float(w_offset[g_base + g]);
        const float v0 = (float(b & 0x0Fu) + off) * sc;
        const float v1 = (float(b >> 4) + off) * sc;
        out_h[o_base + col] = v0;
        out_h[o_base + col + 1u] = v1;
        sum_sq = fma(v0, v0, fma(v1, v1, sum_sq));
    }

    if (norm_flag != 0u) {
        float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 8u) ? sg_buf[tid] : 0.0f;
        tot = simd_sum(tot);
        if (tid == 0u) sg_buf[8] = rsqrt(tot / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_buf[8];
        for (uint c = tid; c < H; c += 256u) {
            out_h[o_base + c] *= inv;
        }
    }
}

kernel void mg_embed_bf16(
    device const uint   *tok_ids [[buffer(0)]],
    device const bfloat *w       [[buffer(1)]],
    device float        *out_h   [[buffer(2)]],
    constant MGParams   &p       [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const uint norm_flag = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    threadgroup float sg_buf[9];
    if (gid >= M) return;

    const uint tok = tok_ids[gid];
    const uint64_t w_base = uint64_t(tok) * uint64_t(H);
    const uint64_t o_base = uint64_t(gid) * uint64_t(H);

    float sum_sq = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        const float v = float(w[w_base + c]);
        out_h[o_base + c] = v;
        sum_sq = fma(v, v, sum_sq);
    }

    if (norm_flag != 0u) {
        float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 8u) ? sg_buf[tid] : 0.0f;
        tot = simd_sum(tot);
        if (tid == 0u) sg_buf[8] = rsqrt(tot / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_buf[8];
        for (uint c = tid; c < H; c += 256u) {
            out_h[o_base + c] *= inv;
        }
    }
}

kernel void mg_rmsnorm_bf16(
    device const float  *src      [[buffer(0)]],
    device const bfloat *w        [[buffer(1)]],
    device bfloat       *out_bf16 [[buffer(2)]],
    device float        *out_f32  [[buffer(3)]],
    device float        *x_sum    [[buffer(4)]],
    device bfloat       *x_t16    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const float eps = as_type<float>(p.u[2]);
    const uint centered = p.u[3];
    const uint write_f32 = p.u[4];
    const uint gs64_mode = p.u[6];
    threadgroup float sg_buf[32];
    threadgroup float sg_gsum[7][32];
    if (gid >= M) return;

    if (H == 6656u) {
        const uint64_t r0 = uint64_t(gid) * 6656u;
        device const float  *sr = src + r0;
        device bfloat       *ob = out_bf16 + r0;
        device float        *of = out_f32 + r0;

        float xv[7];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const float v = sr[i * 1024u + tid];
            xv[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        if (tid < 512u) {
            const float v = sr[6144u + tid];
            xv[6] = v;
            sum_sq = fma(v, v, sum_sq);
        }

        const float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = simd_sum(sg_buf[simd_lane]);
        const float inv = rsqrt(tot * (1.0f / 6656.0f) + eps);

        if (M > 1u) {
            const bool emit_t16 = (M <= 16u) && (p.u[7] == 0u);
            const uint padM = (M <= 8u) ? 8u : 16u;
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[i] * inv * wt;
                const bfloat ov = bfloat(y);
                ob[idx] = ov;
                if (write_f32 != 0u) of[idx] = y;
                if (emit_t16) {
                    x_t16[t16_k64_flat_idx_m16(gid, idx, 6656u)] = ov;
                    if (gid == 0u && M < padM) {
                        for (uint zr = M; zr < padM; ++zr) {
                            x_t16[t16_k64_flat_idx_m16(zr, idx, 6656u)] = bfloat(0.0f);
                        }
                    }
                }
                const float gs = simd_sum(float(ov));
                if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
            }
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[6] * inv * wt;
                const bfloat ov = bfloat(y);
                ob[idx] = ov;
                if (write_f32 != 0u) of[idx] = y;
                if (emit_t16) {
                    x_t16[t16_k64_flat_idx_m16(gid, idx, 6656u)] = ov;
                    if (gid == 0u && M < padM) {
                        for (uint zr = M; zr < padM; ++zr) {
                            x_t16[t16_k64_flat_idx_m16(zr, idx, 6656u)] = bfloat(0.0f);
                        }
                    }
                }
                const float gs = simd_sum(float(ov));
                if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gs64_mode != 0u) {
                if (tid < 104u) {
                    const uint ii = tid >> 4;
                    const uint sg0 = (tid & 15u) << 1;
                    x_sum[uint64_t(gid) * 104u + uint64_t(tid)] = sg_gsum[ii][sg0] + sg_gsum[ii][sg0 + 1u];
                    if (emit_t16 && gid == 0u && M < padM) {
                        for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 104u + uint64_t(tid)] = 0.0f;
                    }
                }
            } else if (tid < 26u) {
                const uint ii = tid >> 2;
                const uint sg0 = (tid & 3u) << 3;
                x_sum[uint64_t(gid) * 26u + uint64_t(tid)] =
                    ((sg_gsum[ii][sg0 + 0u] + sg_gsum[ii][sg0 + 1u]) +
                     (sg_gsum[ii][sg0 + 2u] + sg_gsum[ii][sg0 + 3u])) +
                    ((sg_gsum[ii][sg0 + 4u] + sg_gsum[ii][sg0 + 5u]) +
                     (sg_gsum[ii][sg0 + 6u] + sg_gsum[ii][sg0 + 7u]));
                if (emit_t16 && gid == 0u && M < padM) {
                    for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 26u + uint64_t(tid)] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[i] * inv * wt;
                ob[idx] = bfloat(y);
                if (write_f32 != 0u) of[idx] = y;
            }
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float wt = float(w[idx]);
                if (centered != 0u) wt += 1.0f;
                const float y = xv[6] * inv * wt;
                ob[idx] = bfloat(y);
                if (write_f32 != 0u) of[idx] = y;
            }
        }
    } else {
        const uint64_t row_off = uint64_t(gid) * uint64_t(H);
        float sum_sq = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            const float v = src[row_off + d];
            sum_sq = fma(v, v, sum_sq);
        }
        const float s = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_buf[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = simd_sum(sg_buf[simd_lane]);
        const float inv = rsqrt(tot / float(H) + eps);
        for (uint d = tid; d < H; d += 1024u) {
            const float wt = (centered != 0u) ? (1.0f + float(w[d])) : float(w[d]);
            const float y = src[row_off + d] * inv * wt;
            out_bf16[row_off + d] = bfloat(y);
            if (write_f32 != 0u) out_f32[row_off + d] = y;
        }
    }
}

kernel void mg_post_res_prenorm_f32(
    device float        *h         [[buffer(0)]],
    device const float  *x_in      [[buffer(1)]],
    device const bfloat *w_post    [[buffer(2)]],
    device const bfloat *w_next    [[buffer(3)]],
    device bfloat       *out_bf16  [[buffer(4)]],
    device bfloat       *trace_buf [[buffer(5)]],
    device float        *x_sum     [[buffer(6)]],
    device bfloat       *x_t16     [[buffer(7)]],
    constant MGParams   &p         [[buffer(11)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint H = p.u[1];
    const float eps1 = as_type<float>(p.u[2]);
    const float eps2 = as_type<float>(p.u[3]);
    const uint centered1 = p.u[4];
    const uint centered2 = p.u[5];
    const uint do_next = p.u[6];
    const uint trace_slot = p.u[7];
    const uint trace_row_off = p.u[8];
    const uint SK = (p.u[9] > 1u) ? p.u[9] : 1u;
    const uint skip_ob = p.u[10];
    const uint res_scale_bits = p.u[11];
    threadgroup float sg_buf1[32];
    threadgroup float sg_buf2[32];
    threadgroup float sg_gsum[7][32];
    if (gid >= M) return;

    if (H == 6656u) {
        const uint64_t r0 = uint64_t(gid) * 6656u;
        const uint64_t plane = uint64_t(M) * 6656u;
        device float        *hr = h + r0;
        device const float  *xr = x_in + r0;
        device bfloat       *ob = out_bf16 + r0;
        const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
        device bfloat       *tr = trace_buf +
            (uint64_t(trace_row_off + gid) * 5u + tr_slot_safe) * 6656u;

        float reg[7];
        float sum_sq1 = 0.0f;
        if (SK == 1u) {
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const float v = xr[i * 1024u + tid];
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
            if (tid < 512u) {
                const float v = xr[6144u + tid];
                reg[6] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 6u; ++i) {
                const uint idx = i * 1024u + tid;
                float v = xr[idx];
                for (uint sk = 1u; sk < SK; ++sk) v += xr[uint64_t(sk) * plane + idx];
                reg[i] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
            if (tid < 512u) {
                const uint idx = 6144u + tid;
                float v = xr[idx];
                for (uint sk = 1u; sk < SK; ++sk) v += xr[uint64_t(sk) * plane + idx];
                reg[6] = v;
                sum_sq1 = fma(v, v, sum_sq1);
            }
        }

        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot1 = simd_sum(sg_buf1[simd_lane]);
        const float inv1_0 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);
        const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

        float sum_sq2 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx = i * 1024u + tid;
            float w1 = float(w_post[idx]);
            if (centered1 != 0u) w1 += 1.0f;
            const float hn = hr[idx] + reg[i] * inv1 * w1;
            hr[idx] = hn;
            if (trace_slot < 5u) tr[idx] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                    }
                }
            }
            reg[i] = hn;
            sum_sq2 = fma(hn, hn, sum_sq2);
        }
        if (tid < 512u) {
            const uint idx = 6144u + tid;
            float w1 = float(w_post[idx]);
            if (centered1 != 0u) w1 += 1.0f;
            const float hn = hr[idx] + reg[6] * inv1 * w1;
            hr[idx] = hn;
            if (trace_slot < 5u) tr[idx] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 6656u + idx] = bfloat(hn);
                    }
                }
            }
            reg[6] = hn;
            sum_sq2 = fma(hn, hn, sum_sq2);
        }

        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot2 = simd_sum(sg_buf2[simd_lane]);
            const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);

            if (M > 1u) {
                const bool emit_t16 = (M <= 8u);
                #pragma unroll
                for (uint i = 0u; i < 6u; ++i) {
                    const uint idx = i * 1024u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    const bfloat ov = bfloat(reg[i] * inv2 * w2);
                    if (skip_ob == 0u) ob[idx] = ov;
                    if (emit_t16) {
                        x_t16[t16_k64_flat_idx(gid, idx)] = ov;
                        if (gid == 0u && M < 8u) {
                            for (uint zr = M; zr < 8u; ++zr) {
                                x_t16[t16_k64_flat_idx(zr, idx)] = bfloat(0.0f);
                            }
                        }
                    }
                    const float gs = simd_sum(float(ov));
                    if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
                }
                if (tid < 512u) {
                    const uint idx = 6144u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    const bfloat ov = bfloat(reg[6] * inv2 * w2);
                    if (skip_ob == 0u) ob[idx] = ov;
                    if (emit_t16) {
                        x_t16[t16_k64_flat_idx(gid, idx)] = ov;
                        if (gid == 0u && M < 8u) {
                            for (uint zr = M; zr < 8u; ++zr) {
                                x_t16[t16_k64_flat_idx(zr, idx)] = bfloat(0.0f);
                            }
                        }
                    }
                    const float gs = simd_sum(float(ov));
                    if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 26u) {
                    const uint ii = tid >> 2;
                    const uint sg0 = (tid & 3u) << 3;
                    x_sum[uint64_t(gid) * 26u + uint64_t(tid)] =
                        ((sg_gsum[ii][sg0 + 0u] + sg_gsum[ii][sg0 + 1u]) +
                         (sg_gsum[ii][sg0 + 2u] + sg_gsum[ii][sg0 + 3u])) +
                        ((sg_gsum[ii][sg0 + 4u] + sg_gsum[ii][sg0 + 5u]) +
                         (sg_gsum[ii][sg0 + 6u] + sg_gsum[ii][sg0 + 7u]));
                    if (emit_t16 && gid == 0u && M < 8u) {
                        for (uint zr = M; zr < 8u; ++zr) x_sum[uint64_t(zr) * 26u + uint64_t(tid)] = 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 6u; ++i) {
                    const uint idx = i * 1024u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    ob[idx] = bfloat(reg[i] * inv2 * w2);
                }
                if (tid < 512u) {
                    const uint idx = 6144u + tid;
                    float w2 = float(w_next[idx]);
                    if (centered2 != 0u) w2 += 1.0f;
                    ob[idx] = bfloat(reg[6] * inv2 * w2);
                }
            }
        }
    } else {
        const uint64_t row_off = uint64_t(gid) * uint64_t(H);
        const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
        const uint64_t t_base = uint64_t(trace_row_off + gid) * uint64_t(5u * H) + tr_slot_safe * uint64_t(H);
        float sum_sq1 = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            const float v = x_in[row_off + d];
            sum_sq1 = fma(v, v, sum_sq1);
        }
        const float s1 = simd_sum(sum_sq1);
        if (simd_lane == 0u) sg_buf1[simd_id] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot1 = simd_sum(sg_buf1[simd_lane]);
        const float inv1_0 = rsqrt(tot1 / float(H) + eps1);
        const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

        float sum_sq2 = 0.0f;
        for (uint d = tid; d < H; d += 1024u) {
            const float wt1 = (centered1 != 0u) ? (1.0f + float(w_post[d])) : float(w_post[d]);
            const float hn = h[row_off + d] + x_in[row_off + d] * inv1 * wt1;
            h[row_off + d] = hn;
            if (trace_slot < 5u) trace_buf[t_base + d] = bfloat(hn);
            else if (trace_slot >= 128u) {
                const uint tmask = trace_slot & 31u;
                for (uint ts = 0u; ts < 5u; ++ts) {
                    if ((tmask & (1u << ts)) != 0u) {
                        trace_buf[uint64_t(trace_row_off + gid) * uint64_t(5u * H) + uint64_t(ts) * uint64_t(H) + d] = bfloat(hn);
                    }
                }
            }
            sum_sq2 = fma(hn, hn, sum_sq2);
        }
        if (do_next != 0u) {
            const float s2 = simd_sum(sum_sq2);
            if (simd_lane == 0u) sg_buf2[simd_id] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot2 = simd_sum(sg_buf2[simd_lane]);
            const float inv2 = rsqrt(tot2 / float(H) + eps2);
            for (uint d = tid; d < H; d += 1024u) {
                const float wt2 = (centered2 != 0u) ? (1.0f + float(w_next[d])) : float(w_next[d]);
                out_bf16[row_off + d] = bfloat(h[row_off + d] * inv2 * wt2);
            }
        }
    }
}

kernel void mg_post_res_prenorm_dec_v4(
    device float        *h         [[buffer(0)]],
    device const float  *x_in      [[buffer(1)]],
    device const bfloat *w_post    [[buffer(2)]],
    device const bfloat *w_next    [[buffer(3)]],
    device bfloat       *out_bf16  [[buffer(4)]],
    device bfloat       *trace_buf [[buffer(5)]],
    device float        *x_sum     [[buffer(6)]],
    device bfloat       *x_t16     [[buffer(7)]],
    constant MGParams   &p         [[buffer(11)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const float eps1 = as_type<float>(p.u[2]);
    const float eps2 = as_type<float>(p.u[3]);
    const uint centered1 = p.u[4];
    const uint centered2 = p.u[5];
    const uint do_next = p.u[6];
    const uint trace_slot = p.u[7];
    const uint trace_row_off = p.u[8];
    const uint skip_ob = p.u[10];
    const uint res_scale_bits = p.u[11];
    threadgroup float sg_buf1[8];
    threadgroup float sg_buf2[8];
    threadgroup float sg_gsum[7][8];
    if (gid >= M) return;

    const uint64_t r0 = uint64_t(gid) * 1664u;
    device float4        *hr4 = reinterpret_cast<device float4 *>(h) + r0;
    device const float4  *xr4 = reinterpret_cast<device const float4 *>(x_in) + r0;
    device const bfloat4 *wp4 = reinterpret_cast<device const bfloat4 *>(w_post);
    device const bfloat4 *wn4 = reinterpret_cast<device const bfloat4 *>(w_next);
    device bfloat4       *ob4 = reinterpret_cast<device bfloat4 *>(out_bf16) + r0;
    const uint64_t tr_slot_safe = (trace_slot < 5u) ? uint64_t(trace_slot) : 0ull;
    device bfloat4       *tr4 = reinterpret_cast<device bfloat4 *>(trace_buf) +
        (uint64_t(trace_row_off + gid) * 5u + tr_slot_safe) * 1664u;

    float4 reg[7];
    float sum_sq1 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const float4 v = xr4[i * 256u + tid];
        reg[i] = v;
        sum_sq1 = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq1))));
    }
    if (tid < 128u) {
        const float4 v = xr4[1536u + tid];
        reg[6] = v;
        sum_sq1 = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq1))));
    }

    const float s1 = simd_sum(sum_sq1);
    if (simd_lane == 0u) sg_buf1[simd_id] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot1 = simd_sum((simd_lane < 8u) ? sg_buf1[simd_lane] : 0.0f);
    const float inv1_0 = rsqrt(tot1 * (1.0f / 6656.0f) + eps1);
    const float inv1 = (res_scale_bits != 0u && res_scale_bits != 1065353216u) ? (inv1_0 * as_type<float>(res_scale_bits)) : inv1_0;

    const float c1 = (centered1 != 0u) ? 1.0f : 0.0f;
    float sum_sq2 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const uint idx4 = i * 256u + tid;
        const float4 w1 = float4(wp4[idx4]) + c1;
        const float4 hn = hr4[idx4] + reg[i] * inv1 * w1;
        hr4[idx4] = hn;
        if (trace_slot < 5u) tr4[idx4] = bfloat4(hn);
        else if (trace_slot >= 128u) {
            const uint tmask = trace_slot & 31u;
            device bfloat4 *tr_all4 = reinterpret_cast<device bfloat4 *>(trace_buf);
            for (uint ts = 0u; ts < 5u; ++ts) {
                if ((tmask & (1u << ts)) != 0u) {
                    tr_all4[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 1664u + idx4] = bfloat4(hn);
                }
            }
        }
        reg[i] = hn;
        sum_sq2 = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq2))));
    }
    if (tid < 128u) {
        const uint idx4 = 1536u + tid;
        const float4 w1 = float4(wp4[idx4]) + c1;
        const float4 hn = hr4[idx4] + reg[6] * inv1 * w1;
        hr4[idx4] = hn;
        if (trace_slot < 5u) tr4[idx4] = bfloat4(hn);
        else if (trace_slot >= 128u) {
            const uint tmask = trace_slot & 31u;
            device bfloat4 *tr_all4 = reinterpret_cast<device bfloat4 *>(trace_buf);
            for (uint ts = 0u; ts < 5u; ++ts) {
                if ((tmask & (1u << ts)) != 0u) {
                    tr_all4[(uint64_t(trace_row_off + gid) * 5u + uint64_t(ts)) * 1664u + idx4] = bfloat4(hn);
                }
            }
        }
        reg[6] = hn;
        sum_sq2 = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq2))));
    }

    if (do_next != 0u) {
        const float s2 = simd_sum(sum_sq2);
        if (simd_lane == 0u) sg_buf2[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot2 = simd_sum((simd_lane < 8u) ? sg_buf2[simd_lane] : 0.0f);
        const float inv2 = rsqrt(tot2 * (1.0f / 6656.0f) + eps2);
        const float c2 = (centered2 != 0u) ? 1.0f : 0.0f;
        const uint padM = (M <= 8u) ? 8u : 16u;
        const bool emit_t16 = (p.u[12] == 0u);

        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx4 = i * 256u + tid;
            const uint col = idx4 << 2;
            const float4 w2 = float4(wn4[idx4]) + c2;
            const bfloat4 ov = bfloat4(reg[i] * inv2 * w2);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, gid, col, 6656u, ov);
                if (gid == 0u && M < padM) {
                    for (uint zr = M; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                }
            }
            const float gs = simd_sum((float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w)));
            if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
        }
        if (tid < 128u) {
            const uint idx4 = 1536u + tid;
            const uint col = idx4 << 2;
            const float4 w2 = float4(wn4[idx4]) + c2;
            const bfloat4 ov = bfloat4(reg[6] * inv2 * w2);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, gid, col, 6656u, ov);
                if (gid == 0u && M < padM) {
                    for (uint zr = M; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                }
            }
            const float gs = simd_sum((float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w)));
            if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 26u) {
            const uint ii = tid >> 2;
            const uint sg0 = (tid & 3u) << 1;
            x_sum[uint64_t(gid) * 26u + uint64_t(tid)] = sg_gsum[ii][sg0] + sg_gsum[ii][sg0 + 1u];
            if (gid == 0u && M < padM) {
                for (uint zr = M; zr < padM; ++zr) x_sum[uint64_t(zr) * 26u + uint64_t(tid)] = 0.0f;
            }
        }
    }
}

kernel void mg_q4_gemv_m1(
    device const bfloat           *X_bf16  [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y       [[buffer(2)]],
    device coherent(device) float *PartSal [[buffer(3)]],
    device atomic_uint            *locks   [[buffer(4)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.y;
    const uint nt = gid.x;
    const uint row_tg = nt * 32u;
    if (row_tg >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nr_base = simd_id * 8u;
    const uint sub_s = simd_lane >> 3;
    device const uint    *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
    device const bfloat4 *X4     = (device const bfloat4 *)X_bf16;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    float tot[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) tot[r] = simd_sum(acc[r]);

    if (SK == 1u) {
        if (simd_lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = tot[r];
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y[uint64_t(row_tg + nr_base + uint(r))] = v;
            }
        }
        return;
    }

    const uint tile_id = nt;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * 32ull;
    const uint64_t my_off = tile_base + uint64_t(sk) * 32ull;
    if (simd_lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) PartSal[my_off + uint64_t(nr_base + uint(r))] = tot[r];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < 32u) {
        float sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                sum = sum + PartSal[tile_base + uint64_t(s) * 32ull + uint64_t(tid)];
            }
        }
        if (apply_softcap != 0u) sum = softcap * tanh(clamp((sum * mult) / softcap, -20.0f, 20.0f));
        Y[uint64_t(row_tg + tid)] = sum;
    }
}

kernel void mg_q4_gemv_m1_argmax(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *PartV  [[buffer(2)]],
    device uint               *PartI  [[buffer(3)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint nt = gid.x;
    const uint row_tg = nt * 32u;
    if (row_tg >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint nr_base = simd_id * 8u;
    device const uint *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
    device const bfloat4 *X4 = (device const bfloat4 *)X_bf16;
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0u; g < G; ++g) {
        const uint64_t tidx = nt_g_base + uint64_t(g);
        device const uint *tile_wp = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
        device const half2 *tile_wso = d.wso + tidx * 32ull + uint64_t(nr_base);
        const uint col4 = (g << 6) + (simd_lane << 1);
        const float4 x0 = float4(X4[col4]);
        const float4 x1 = float4(X4[col4 + 1u]);
        const float4 xs = x0 + x1;
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float2 so = float2(tile_wso[r]);
            acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
        }
    }

    float tot[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) tot[r] = simd_sum(acc[r]);

    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];
    if (simd_lane == 0u) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint col = row_tg + nr_base + uint(r);
            if (col < N) {
                const float v = softcap * tanh(clamp((tot[r] * mult) / softcap, -20.0f, 20.0f));
                if (v > bv || (v == bv && col < bi)) { bv = v; bi = col; }
            }
        }
        sg_v[simd_id] = bv;
        sg_i[simd_id] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sg_v[0];
        uint fi = sg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        PartV[nt] = fv;
        PartI[nt] = fi;
    }
}

kernel void mg_q4_multi_m1(
    device const bfloat           *X_bf16  [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y0      [[buffer(2)]],
    device float                  *Y1      [[buffer(3)]],
    device float                  *Y2      [[buffer(4)]],
    device float                  *Y3      [[buffer(5)]],
    device coherent(device) float *PartSal [[buffer(6)]],
    device atomic_uint            *locks   [[buffer(7)]],
    constant MGParams             &p       [[buffer(11)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    if (sk >= SK) return;

    const uint t0 = descs[desc_base + 0u].N >> 5;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 5) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 5) : 0u;

    uint proj_i;
    uint nt;
    device float *Y_ptr;
    if (gid.x < t0) {
        proj_i = 0u; nt = gid.x; Y_ptr = Y0;
    } else if (gid.x < t0 + t1) {
        proj_i = 1u; nt = gid.x - t0; Y_ptr = Y1;
    } else if (gid.x < t0 + t1 + t2) {
        proj_i = 2u; nt = gid.x - t0 - t1; Y_ptr = Y2;
    } else {
        proj_i = 3u; nt = gid.x - t0 - t1 - t2; Y_ptr = Y3;
    }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint row_tg = nt * 32u;
    if (row_tg >= d.N) return;

    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nr_base = simd_id * 8u;
    const uint sub_s = simd_lane >> 3;
    device const uint    *wp_u32 = reinterpret_cast<device const uint *>(d.wp);
    device const bfloat4 *X4     = (device const bfloat4 *)X_bf16;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wp_u32 + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = d.wso  + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    float tot[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) tot[r] = simd_sum(acc[r]);

    if (SK == 1u) {
        if (simd_lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) Y_ptr[uint64_t(row_tg + nr_base + uint(r))] = tot[r];
        }
        return;
    }

    const uint tile_id = gid.x;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * 32ull;
    const uint64_t my_off = tile_base + uint64_t(sk) * 32ull;
    if (simd_lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) PartSal[my_off + uint64_t(nr_base + uint(r))] = tot[r];
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < 32u) {
        float sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                sum = sum + PartSal[tile_base + uint64_t(s) * 32ull + uint64_t(tid)];
            }
        }
        Y_ptr[uint64_t(row_tg + tid)] = sum;
    }
}

kernel void mg_q4_gate_up_swiglu_m1(
    device const bfloat           *X_bf16   [[buffer(0)]],
    device const MGLinearDesc     *descs    [[buffer(1)]],
    device bfloat                 *out_bf16 [[buffer(2)]],
    device coherent(device) float *PartSal  [[buffer(3)]],
    device atomic_uint            *locks    [[buffer(4)]],
    constant MGParams             &p        [[buffer(11)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint simd_lane                          [[thread_index_in_simdgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.y;
    const uint nt = gid.x;
    const uint row_tg = nt * 32u;
    if (row_tg >= N || sk >= SK) return;

    const uint nr_base = simd_id * 8u;
    const uint sub_s = simd_lane >> 3;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const bool is_gs64 = (dg.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    device const uint    *wpg = reinterpret_cast<device const uint *>(dg.wp);
    device const uint    *wpu = reinterpret_cast<device const uint *>(du.wp);
    device const bfloat4 *X4  = (device const bfloat4 *)X_bf16;

    const uint g_chunk = (G + SK - 1u) / SK;
    const uint g_beg = min(sk * g_chunk, G);
    const uint g_end = min(g_beg + g_chunk, G);
    const uint64_t nt_g_base = uint64_t(nt) * uint64_t(G);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpg    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = dg.wso + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpg    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = dg.wso + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    threadgroup float tg_gate[32];
    const uint tile_id = nt;
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * 64ull;
    const uint64_t my_off = tile_base + uint64_t(sk) * 64ull;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float gs = simd_sum(acc[r]);
        if (simd_lane == 0u) {
            if (SK == 1u) tg_gate[nr_base + uint(r)] = gs;
            else PartSal[my_off + uint64_t(nr_base + uint(r))] = gs;
        }
        acc[r] = 0.0f;
    }

    if (!is_gs64) {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpu    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = du.wso + tidx * 32ull   + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    } else {
        for (uint g = g_beg; g < g_end; ++g) {
            const uint64_t tidx = nt_g_base + uint64_t(g);
            device const uint  *tile_wp  = wpu    + tidx * 1024ull + uint64_t(nr_base) * 32ull + uint64_t(simd_lane);
            device const half2 *tile_wso = du.wso + tidx * 128ull  + uint64_t(sub_s) * 32ull + uint64_t(nr_base);
            const uint col4 = (g << 6) + (simd_lane << 1);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 xs = x0 + x1;
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 so = float2(tile_wso[r]);
                acc[r] = fma(so.y, xsum, fma(so.x, q4_h4f_raw_dot_u32(tile_wp[r * 32], x0, x1), acc[r]));
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    if (SK == 1u) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float uv = simd_sum(acc[r]);
            if (simd_lane == 0u) {
                const float gv = tg_gate[nr_base + uint(r)];
                out_bf16[uint64_t(row_tg + nr_base + uint(r))] =
                    bfloat((gv / (1.0f + exp2(-gv * l2e))) * uv);
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float uv = simd_sum(acc[r]);
        if (simd_lane == 0u) PartSal[my_off + 32ull + uint64_t(nr_base + uint(r))] = uv;
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < 32u) {
        float gs = 0.0f, us = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                const uint64_t b = tile_base + uint64_t(s) * 64ull + uint64_t(tid);
                gs = gs + PartSal[b];
                us = us + PartSal[b + 32ull];
            }
        }
        out_bf16[uint64_t(row_tg + tid)] = bfloat((gs / (1.0f + exp2(-gs * l2e))) * us);
    }
}

kernel void mg_q4_gemv_m1_nosal(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y      [[buffer(2)]],
    constant MGParams         &p      [[buffer(11)]],
    uint gid                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint row0 = gid * 4u;
    if (row0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nt = row0 >> 5;
    const uint nr0 = row0 & 31u;
    const uint k_half = lane >> 4;
    const uint l16 = lane & 15u;
    const uint sub_s = l16 >> 2;
    device const uint2   *wp2 = reinterpret_cast<device const uint2 *>(d.wp);
    device const bfloat4 *X4  = reinterpret_cast<device const bfloat4 *>(X_bf16);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!is_gs64) {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wp2 + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = d.wso + tidx * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    } else {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wp2 + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = d.wso + tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    }

    threadgroup float red[8][4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u && row0 + tid < N) {
        float tot = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]))
                  + ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
        if (apply_softcap != 0u) tot = softcap * tanh(clamp((tot * mult) / softcap, -20.0f, 20.0f));
        Y[uint64_t(row0 + tid)] = tot;
    }
}

kernel void mg_q4_multi_m1_nosal(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y0     [[buffer(2)]],
    device float              *Y1     [[buffer(3)]],
    device float              *Y2     [[buffer(4)]],
    device float              *Y3     [[buffer(5)]],
    constant MGParams         &p      [[buffer(11)]],
    uint gid                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]])
{
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint t0 = descs[desc_base + 0u].N >> 2;
    const uint t1 = (n_projs > 1u) ? (descs[desc_base + 1u].N >> 2) : 0u;
    const uint t2 = (n_projs > 2u) ? (descs[desc_base + 2u].N >> 2) : 0u;

    uint proj_i;
    uint g4;
    device float *Y_ptr;
    if (gid < t0) { proj_i = 0u; g4 = gid; Y_ptr = Y0; }
    else if (gid < t0 + t1) { proj_i = 1u; g4 = gid - t0; Y_ptr = Y1; }
    else if (gid < t0 + t1 + t2) { proj_i = 2u; g4 = gid - t0 - t1; Y_ptr = Y2; }
    else { proj_i = 3u; g4 = gid - t0 - t1 - t2; Y_ptr = Y3; }

    const MGLinearDesc d = descs[desc_base + proj_i];
    const uint row0 = g4 * 4u;
    if (row0 >= d.N) return;

    const bool is_gs64 = (d.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nt = row0 >> 5;
    const uint nr0 = row0 & 31u;
    const uint k_half = lane >> 4;
    const uint l16 = lane & 15u;
    const uint sub_s = l16 >> 2;
    device const uint2   *wp2 = reinterpret_cast<device const uint2 *>(d.wp);
    device const bfloat4 *X4  = reinterpret_cast<device const bfloat4 *>(X_bf16);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!is_gs64) {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wp2 + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = d.wso + tidx * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    } else {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wp2 + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = d.wso + tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    }

    threadgroup float red[8][4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u && row0 + tid < d.N) {
        Y_ptr[uint64_t(row0 + tid)] =
            ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]))
          + ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
    }
}

kernel void mg_q4_gu_m1_nosal(
    device const bfloat       *X_bf16   [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    constant MGParams         &p        [[buffer(11)]],
    uint gid                            [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]])
{
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint row0 = gid * 4u;
    if (row0 >= N) return;

    const MGLinearDesc dg = descs[desc_base];
    const MGLinearDesc du = descs[desc_base + 1u];
    const bool is_gs64 = (dg.flags & 1ull) != 0ull;
    const uint G = K >> 8;
    const uint nt = row0 >> 5;
    const uint nr0 = row0 & 31u;
    const uint k_half = lane >> 4;
    const uint l16 = lane & 15u;
    const uint sub_s = l16 >> 2;
    device const uint2   *wpg = reinterpret_cast<device const uint2 *>(dg.wp);
    device const uint2   *wpu = reinterpret_cast<device const uint2 *>(du.wp);
    device const bfloat4 *X4  = reinterpret_cast<device const bfloat4 *>(X_bf16);
    const uint64_t nt_g = uint64_t(nt) * uint64_t(G);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!is_gs64) {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wpg + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = dg.wso + tidx * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    } else {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wpg + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = dg.wso + tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    }

    threadgroup float red[8][4];
    threadgroup float g_tot[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
        acc[r] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        g_tot[tid] = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]))
                   + ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
    }

    if (!is_gs64) {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wpu + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = du.wso + tidx * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    } else {
        for (uint g = sg * 2u + k_half; g < G; g += 16u) {
            const uint64_t tidx = nt_g + uint64_t(g);
            device const uint2 *tw = wpu + tidx * 512ull + uint64_t(nr0) * 16ull + uint64_t(l16);
            device const half2 *ts = du.wso + tidx * 128ull + uint64_t(sub_s) * 32ull + uint64_t(nr0);
            const uint col4 = (g << 6) + (l16 << 2);
            const float4 x0 = float4(X4[col4]);
            const float4 x1 = float4(X4[col4 + 1u]);
            const float4 x2 = float4(X4[col4 + 2u]);
            const float4 x3 = float4(X4[col4 + 3u]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint2 q = tw[r * 16u];
                const float2 so = float2(ts[r]);
                const float dv = q4_h4f_raw_dot_u32(q.x, x0, x1) + q4_h4f_raw_dot_u32(q.y, x2, x3);
                acc[r] = fma(so.y, xsum, fma(so.x, dv, acc[r]));
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u && row0 + tid < N) {
        const float gv = g_tot[tid];
        const float uv = ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]))
                       + ((red[4][tid] + red[5][tid]) + (red[6][tid] + red[7][tid]));
        const float l2e = 1.4426950408889634f;
        out_bf16[uint64_t(row0 + tid)] = bfloat((gv / (1.0f + exp2(-gv * l2e))) * uv);
    }
}

kernel void mg_bf16_gemv(
    device const bfloat *X_bf16 [[buffer(0)]],
    device const bfloat *W      [[buffer(1)]],
    device float        *Y      [[buffer(2)]],
    constant MGParams   &p      [[buffer(11)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint apply_softcap = p.u[3];
    const float mult = as_type<float>(p.u[4]);
    const float softcap = as_type<float>(p.u[5]);

    const uint row = gid.x * 4u + simd_id;
    const uint m0 = gid.y * 8u;
    if (row >= N || m0 >= M) return;

    const uint m_max = M - 1u;
    const uint64_t k4 = uint64_t(K >> 2);
    device const bfloat4 *W4 = (device const bfloat4 *)W + uint64_t(row) * k4;
    device const bfloat4 *Xb = (device const bfloat4 *)X_bf16;

    float acc[8];
    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (uint j = simd_lane; j < uint(k4); j += 32u) {
        const float4 wv = float4(W4[j]);
        #pragma unroll
        for (uint mi = 0u; mi < 8u; ++mi) {
            const uint gm = min(m0 + mi, m_max);
            acc[mi] += dot(float4(Xb[uint64_t(gm) * k4 + j]), wv);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 8u; ++mi) {
        float tot = simd_sum(acc[mi]);
        if (simd_lane == 0u && (m0 + mi) < M) {
            if (apply_softcap != 0u) tot = softcap * tanh(clamp((tot * mult) / softcap, -20.0f, 20.0f));
            Y[uint64_t(m0 + mi) * uint64_t(N) + uint64_t(row)] = tot;
        }
    }
}

inline void mg_kv_q4_store_head(
    device uchar *dst,
    float a0, float a1, float b0, float b1,
    uint simd_lane)
{
    const float mn0 = simd_min(a0), mx0 = simd_max(a0);
    const float mn1 = simd_min(a1), mx1 = simd_max(a1);
    const float mn2 = simd_min(b0), mx2 = simd_max(b0);
    const float mn3 = simd_min(b1), mx3 = simd_max(b1);

    const half hmn0 = half(mn0), hsc0 = half((mx0 > mn0) ? ((mx0 - mn0) * (1.0f / 15.0f)) : 0.0f);
    const half hmn1 = half(mn1), hsc1 = half((mx1 > mn1) ? ((mx1 - mn1) * (1.0f / 15.0f)) : 0.0f);
    const half hmn2 = half(mn2), hsc2 = half((mx2 > mn2) ? ((mx2 - mn2) * (1.0f / 15.0f)) : 0.0f);
    const half hmn3 = half(mn3), hsc3 = half((mx3 > mn3) ? ((mx3 - mn3) * (1.0f / 15.0f)) : 0.0f);

    const float fsc0 = float(hsc0), fsc1 = float(hsc1), fsc2 = float(hsc2), fsc3 = float(hsc3);
    const uint q0 = uint(clamp(rint((a0 - float(hmn0)) * ((fsc0 > 0.0f) ? (1.0f / fsc0) : 0.0f)), 0.0f, 15.0f));
    const uint q1 = uint(clamp(rint((a1 - float(hmn1)) * ((fsc1 > 0.0f) ? (1.0f / fsc1) : 0.0f)), 0.0f, 15.0f));
    const uint q2 = uint(clamp(rint((b0 - float(hmn2)) * ((fsc2 > 0.0f) ? (1.0f / fsc2) : 0.0f)), 0.0f, 15.0f));
    const uint q3 = uint(clamp(rint((b1 - float(hmn3)) * ((fsc3 > 0.0f) ? (1.0f / fsc3) : 0.0f)), 0.0f, 15.0f));

    const uint q_pack = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint g = simd_lane >> 3;
    const uint s = (simd_lane & 7u) << 2;
    const uint sh = g << 2;
    const uint p0 = (simd_shuffle(q_pack, s + 0u) >> sh) & 15u;
    const uint p1 = (simd_shuffle(q_pack, s + 1u) >> sh) & 15u;
    const uint p2 = (simd_shuffle(q_pack, s + 2u) >> sh) & 15u;
    const uint p3 = (simd_shuffle(q_pack, s + 3u) >> sh) & 15u;
    reinterpret_cast<device ushort *>(dst)[simd_lane] = ushort(p0 | (p1 << 4) | (p2 << 8) | (p3 << 12));

    device half2 *sm = reinterpret_cast<device half2 *>(dst + 64u);
    if (simd_lane == 0u) sm[0] = half2(hsc0, hmn0);
    if (simd_lane == 1u) sm[1] = half2(hsc1, hmn1);
    if (simd_lane == 2u) sm[2] = half2(hsc2, hmn2);
    if (simd_lane == 3u) sm[3] = half2(hsc3, hmn3);
}

inline float4 mg_kv_deq4_f4(device const uchar *cache_bytes, uint slot, uint kvh, uint c4)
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

kernel void mg_qk_norm_rope_kv(
    device float        *Q       [[buffer(0)]],
    device const float  *K_in    [[buffer(1)]],
    device const float  *V_in    [[buffer(2)]],
    device bfloat       *K_cache [[buffer(3)]],
    device bfloat       *V_cache [[buffer(4)]],
    device const uint   *pos_buf [[buffer(5)]],
    device bfloat       *Q_pk    [[buffer(6)]],
    constant MGParams   &p       [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const float eps = as_type<float>(p.u[4]);
    const float q_scale = as_type<float>(p.u[5]);
    const float theta = as_type<float>(p.u[6]);
    const uint use_pos_buf = p.u[7];
    const uint pack_q_bf16 = p.u[8];
    const uint is_q4 = p.u[9];

    const uint pair_id = gid.x;
    const uint m = gid.y;
    if (pair_id >= 17u || m >= M) return;
    const uint d0 = simd_lane;
    const uint d1 = simd_lane + 32u;

    const uint pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[m]) : (base_pos + m);

    float cs0 = 1.0f, sn0 = 0.0f, cs1 = 1.0f, sn1 = 0.0f;
    if (is_sliding != 0u) {
        const float neg_log2_t = -log2(theta) * (1.0f / 64.0f);
        const float fpos = float(pos);
        sn0 = sincos(fpos * exp2(neg_log2_t * float(d0)), cs0);
        sn1 = sincos(fpos * exp2(neg_log2_t * float(d1)), cs1);
    }

    if (pair_id < 16u) {
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint hid = (pair_id << 1) + sub;
            const uint64_t qoff = uint64_t(m) * 4096u + uint64_t(hid) * 128u;
            float a0 = Q[qoff + d0];
            float b0 = Q[qoff + d0 + 64u];
            float a1 = Q[qoff + d1];
            float b1 = Q[qoff + d1 + 64u];

            const float sq = simd_sum(fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps) * q_scale;
            a0 *= inv; b0 *= inv;
            a1 *= inv; b1 *= inv;

            if (is_sliding != 0u) {
                const float na0 = a0 * cs0 - b0 * sn0;
                const float nb0 = b0 * cs0 + a0 * sn0;
                const float na1 = a1 * cs1 - b1 * sn1;
                const float nb1 = b1 * cs1 + a1 * sn1;
                a0 = na0; b0 = nb0;
                a1 = na1; b1 = nb1;
            }
            if (pack_q_bf16 != 0u) {
                const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
                const uint m_pad = (M + 3u) & ~3u;
                const uint kvh = hid >> 4;
                const uint ql = hid & 15u;
                const uint64_t pk_off = ((uint64_t(kvh) * uint64_t(m_pad) + uint64_t(m)) * 16ull + uint64_t(ql)) * 128ull;
                Q_pk[pk_off + d0] = bfloat(a0 * scale_log2);
                Q_pk[pk_off + d0 + 64u] = bfloat(b0 * scale_log2);
                Q_pk[pk_off + d1] = bfloat(a1 * scale_log2);
                Q_pk[pk_off + d1 + 64u] = bfloat(b1 * scale_log2);
                if (m == M - 1u) {
                    for (uint zm = M; zm < m_pad; ++zm) {
                        const uint64_t z_off = ((uint64_t(kvh) * uint64_t(m_pad) + uint64_t(zm)) * 16ull + uint64_t(ql)) * 128ull;
                        Q_pk[z_off + d0] = 0.0bf;
                        Q_pk[z_off + d0 + 64u] = 0.0bf;
                        Q_pk[z_off + d1] = 0.0bf;
                        Q_pk[z_off + d1 + 64u] = 0.0bf;
                    }
                }
            } else {
                Q[qoff + d0] = a0;
                Q[qoff + d0 + 64u] = b0;
                Q[qoff + d1] = a1;
                Q[qoff + d1 + 64u] = b1;
            }
        }
    } else {
        const uint slot = (is_sliding != 0u) ? ((base_pos + m) & 4095u) : (base_pos + m);
        for (uint kvh = 0u; kvh < 2u; ++kvh) {
            const uint64_t koff = uint64_t(m) * 256u + uint64_t(kvh) * 128u;
            float a0 = K_in[koff + d0];
            float b0 = K_in[koff + d0 + 64u];
            float a1 = K_in[koff + d1];
            float b1 = K_in[koff + d1 + 64u];

            const float sq = simd_sum(fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps);
            a0 *= inv; b0 *= inv;
            a1 *= inv; b1 *= inv;

            if (is_sliding != 0u) {
                const float na0 = a0 * cs0 - b0 * sn0;
                const float nb0 = b0 * cs0 + a0 * sn0;
                const float na1 = a1 * cs1 - b1 * sn1;
                const float nb1 = b1 * cs1 + a1 * sn1;
                a0 = na0; b0 = nb0;
                a1 = na1; b1 = nb1;
            }
            if (is_q4 != 0u) {
                const uint64_t q4_off = (uint64_t(slot) * 2ull + uint64_t(kvh)) * 80ull;
                mg_kv_q4_store_head(reinterpret_cast<device uchar *>(K_cache) + q4_off,
                                    a0, a1, b0, b1, simd_lane);
                mg_kv_q4_store_head(reinterpret_cast<device uchar *>(V_cache) + q4_off,
                                    V_in[koff + d0], V_in[koff + d1],
                                    V_in[koff + d0 + 64u], V_in[koff + d1 + 64u], simd_lane);
            } else {
                const uint64_t dst_off = uint64_t(slot) * 256u + uint64_t(kvh) * 128u;
                K_cache[dst_off + d0] = bfloat(a0);
                K_cache[dst_off + d0 + 64u] = bfloat(b0);
                K_cache[dst_off + d1] = bfloat(a1);
                K_cache[dst_off + d1 + 64u] = bfloat(b1);
                V_cache[dst_off + d0] = bfloat(V_in[koff + d0]);
                V_cache[dst_off + d0 + 64u] = bfloat(V_in[koff + d0 + 64u]);
                V_cache[dst_off + d1] = bfloat(V_in[koff + d1]);
                V_cache[dst_off + d1 + 64u] = bfloat(V_in[koff + d1 + 64u]);
            }
        }
    }
}

kernel void mg_attn_gqa16_direct(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    device float        *x_sum    [[buffer(7)]],
    device bfloat       *x_t16    [[buffer(8)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint use_tree_mask = p.u[4];
    const uint use_pos_buf = p.u[5];
    const uint no_t16 = p.u[7];
    const uint is_q4 = p.u[9];
    threadgroup float sg_s[4];

    const uint qh = gid.x * 4u + simd_id;
    const uint m = gid.y;
    if (qh >= 32u || m >= M) return;

    const uint kvh = qh >> 4;
    const uint cur_pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[m]) : (base_pos + m);
    const uint start_p = (is_sliding != 0u && cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t q_off4 = (uint64_t(m) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 q4 = ((device const float4 *)Q)[q_off4 + simd_lane];
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = float4(0.0f);

    if (use_tree_mask == 0u) {
        const uint total_keys = cur_pos - start_p + 1u;
        for (uint step = 0u; step < total_keys; ++step) {
            const uint kp = start_p + step;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    } else {
        if (start_p < base_pos) {
            const uint pref_keys = base_pos - start_p;
            for (uint step = 0u; step < pref_keys; ++step) {
                const uint kp = start_p + step;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                const float4 k4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
                const float score = simd_sum(dot(q4, k4)) * scale_log2;
                const float m_new = max(m_i, score);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
                const float beta = exp2(score - m_new);
                const float4 v4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
                acc = fma(v4, beta, acc * alpha);
                l_i = fma(l_i, alpha, beta);
                m_i = m_new;
            }
        }
        const uint msk = tree_msk[m];
        for (uint j = 0u; j < M; ++j) {
            if (((msk >> j) & 1u) == 0u) continue;
            const uint slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    }

    const float4 o_norm = (l_i > 0.0f) ? (acc / l_i) : float4(0.0f);
    const float4 g4 = ((device const float4 *)Gate)[q_off4 + simd_lane];
    const float4 sig = 1.0f / (1.0f + exp2(-g4 * 1.4426950408889634f));
    const bfloat4 ob = bfloat4(o_norm * sig);
    if (p.u[6] == 0u) ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    const uint t16_tot = (no_t16 == 0u) ? ((M >= 2u && M <= 16u) ? M : 0u) : ((no_t16 >= 2u && no_t16 <= 16u) ? no_t16 : 0u);
    const uint t16_row = (no_t16 >= 2u) ? (p.u[8] + m) : m;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    if (t16_tot != 0u) {
        const uint col = qh * 128u + simd_lane * 4u;
        t16_k64_store_bf4_m16(x_t16, t16_row, col, 4096u, ob);
        if (t16_row == 0u && t16_tot < padM) {
            for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
        }
    }
    const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
    if (simd_lane == 0u) sg_s[simd_id] = hs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2u) {
        x_sum[uint64_t(m) * 16u + uint64_t(gid.x * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
        if (t16_tot != 0u && t16_tot < padM && t16_row == 0u) {
            for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16u + uint64_t(gid.x * 2u + tid)] = 0.0f;
        }
    }
}

kernel void mg_attn_gqa16_prefill(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint is_q4 = p.u[3];
    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    threadgroup float sg_s[2][16];

    const uint kvh = gid.x;
    const uint m0 = gid.y * 2u;
    if (kvh >= 2u || m0 >= M) return;
    const uint m1 = m0 + 1u;
    const bool has_m1 = (m1 < M);

    const uint qh0 = kvh * 16u + simd_id;
    const uint qh1 = qh0 + 8u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t qo00 = (uint64_t(m0) * 4096u + uint64_t(qh0) * 128u) >> 2;
    const uint64_t qo01 = (uint64_t(m0) * 4096u + uint64_t(qh1) * 128u) >> 2;
    const uint64_t qo10 = has_m1 ? ((uint64_t(m1) * 4096u + uint64_t(qh0) * 128u) >> 2) : qo00;
    const uint64_t qo11 = has_m1 ? ((uint64_t(m1) * 4096u + uint64_t(qh1) * 128u) >> 2) : qo01;

    const float4 q00 = ((device const float4 *)Q)[qo00 + simd_lane];
    const float4 q01 = ((device const float4 *)Q)[qo01 + simd_lane];
    const float4 q10 = has_m1 ? ((device const float4 *)Q)[qo10 + simd_lane] : float4(0.0f);
    const float4 q11 = has_m1 ? ((device const float4 *)Q)[qo11 + simd_lane] : float4(0.0f);

    float mi00 = -INFINITY, li00 = 0.0f; float4 ac00 = float4(0.0f);
    float mi01 = -INFINITY, li01 = 0.0f; float4 ac01 = float4(0.0f);
    float mi10 = -INFINITY, li10 = 0.0f; float4 ac10 = float4(0.0f);
    float mi11 = -INFINITY, li11 = 0.0f; float4 ac11 = float4(0.0f);

    const uint pos0 = base_pos + m0;
    const uint pos1 = has_m1 ? (base_pos + m1) : pos0;
    const uint start0 = (is_sliding != 0u && pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    const uint start1 = (is_sliding != 0u && pos1 >= 2047u) ? (pos1 - 2047u) : 0u;

    const uint ld_s0 = tid >> 5;
    const uint ld_l  = tid & 31u;
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);

    for (uint kp_blk = start0; kp_blk <= pos1; kp_blk += 16u) {
        const uint blk_len = min(16u, pos1 - kp_blk + 1u);
        if (ld_s0 < blk_len) {
            const uint kp = kp_blk + ld_s0;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            sK[ld_s0][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l)) : K4[off4 + ld_l];
            sV[ld_s0][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l)) : V4[off4 + ld_l];
        }
        const uint ld_s1 = ld_s0 + 8u;
        if (ld_s1 < blk_len) {
            const uint kp = kp_blk + ld_s1;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            sK[ld_s1][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l)) : K4[off4 + ld_l];
            sV[ld_s1][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l)) : V4[off4 + ld_l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_blk = (blk_len == 16u) && has_m1 && (kp_blk >= start1) && (kp_blk + 15u <= pos0);
        if (full_blk) {

            for (uint sub = 0u; sub < 16u; sub += 8u) {
                float sc00[8], sc01[8], sc10[8], sc11[8];
                float mx00 = mi00, mx01 = mi01, mx10 = mi10, mx11 = mi11;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    const float4 k4 = float4(sK[sub + b][simd_lane]);
                    const float s00 = simd_sum(dot(q00, k4)) * scale_log2; sc00[b] = s00; mx00 = max(mx00, s00);
                    const float s01 = simd_sum(dot(q01, k4)) * scale_log2; sc01[b] = s01; mx01 = max(mx01, s01);
                    const float s10 = simd_sum(dot(q10, k4)) * scale_log2; sc10[b] = s10; mx10 = max(mx10, s10);
                    const float s11 = simd_sum(dot(q11, k4)) * scale_log2; sc11[b] = s11; mx11 = max(mx11, s11);
                }
                const float a00 = (mi00 == -INFINITY) ? 0.0f : exp2(mi00 - mx00); ac00 *= a00; li00 *= a00; mi00 = mx00;
                const float a01 = (mi01 == -INFINITY) ? 0.0f : exp2(mi01 - mx01); ac01 *= a01; li01 *= a01; mi01 = mx01;
                const float a10 = (mi10 == -INFINITY) ? 0.0f : exp2(mi10 - mx10); ac10 *= a10; li10 *= a10; mi10 = mx10;
                const float a11 = (mi11 == -INFINITY) ? 0.0f : exp2(mi11 - mx11); ac11 *= a11; li11 *= a11; mi11 = mx11;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    const float4 v4 = float4(sV[sub + b][simd_lane]);
                    const float b00 = exp2(sc00[b] - mx00); ac00 = fma(v4, b00, ac00); li00 += b00;
                    const float b01 = exp2(sc01[b] - mx01); ac01 = fma(v4, b01, ac01); li01 += b01;
                    const float b10 = exp2(sc10[b] - mx10); ac10 = fma(v4, b10, ac10); li10 += b10;
                    const float b11 = exp2(sc11[b] - mx11); ac11 = fma(v4, b11, ac11); li11 += b11;
                }
            }
        } else {
            for (uint b = 0u; b < blk_len; ++b) {
                const uint kp = kp_blk + b;
                const float4 k4 = float4(sK[b][simd_lane]);
                const float4 v4 = float4(sV[b][simd_lane]);
                if (kp <= pos0) {
                    {
                        const float sc = simd_sum(dot(q00, k4)) * scale_log2;
                        const float mn = max(mi00, sc);
                        const float a = (mi00 == -INFINITY) ? 0.0f : exp2(mi00 - mn);
                        const float bt = exp2(sc - mn);
                        ac00 = fma(v4, bt, ac00 * a); li00 = fma(li00, a, bt); mi00 = mn;
                    }
                    {
                        const float sc = simd_sum(dot(q01, k4)) * scale_log2;
                        const float mn = max(mi01, sc);
                        const float a = (mi01 == -INFINITY) ? 0.0f : exp2(mi01 - mn);
                        const float bt = exp2(sc - mn);
                        ac01 = fma(v4, bt, ac01 * a); li01 = fma(li01, a, bt); mi01 = mn;
                    }
                }
                if (has_m1 && kp >= start1) {
                    {
                        const float sc = simd_sum(dot(q10, k4)) * scale_log2;
                        const float mn = max(mi10, sc);
                        const float a = (mi10 == -INFINITY) ? 0.0f : exp2(mi10 - mn);
                        const float bt = exp2(sc - mn);
                        ac10 = fma(v4, bt, ac10 * a); li10 = fma(li10, a, bt); mi10 = mn;
                    }
                    {
                        const float sc = simd_sum(dot(q11, k4)) * scale_log2;
                        const float mn = max(mi11, sc);
                        const float a = (mi11 == -INFINITY) ? 0.0f : exp2(mi11 - mn);
                        const float bt = exp2(sc - mn);
                        ac11 = fma(v4, bt, ac11 * a); li11 = fma(li11, a, bt); mi11 = mn;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float l2e = 1.4426950408889634f;
    {
        const float4 o = (li00 > 0.0f) ? (ac00 / li00) : float4(0.0f);
        const float4 g = ((device const float4 *)Gate)[qo00 + simd_lane];
        const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
        ((device bfloat4 *)Out_bf16)[qo00 + simd_lane] = ob;
        const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
        if (simd_lane == 0u) sg_s[0][simd_id] = hs;
    }
    {
        const float4 o = (li01 > 0.0f) ? (ac01 / li01) : float4(0.0f);
        const float4 g = ((device const float4 *)Gate)[qo01 + simd_lane];
        const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
        ((device bfloat4 *)Out_bf16)[qo01 + simd_lane] = ob;
        const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
        if (simd_lane == 0u) sg_s[0][simd_id + 8u] = hs;
    }
    if (has_m1) {
        {
            const float4 o = (li10 > 0.0f) ? (ac10 / li10) : float4(0.0f);
            const float4 g = ((device const float4 *)Gate)[qo10 + simd_lane];
            const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
            ((device bfloat4 *)Out_bf16)[qo10 + simd_lane] = ob;
            const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if (simd_lane == 0u) sg_s[1][simd_id] = hs;
        }
        {
            const float4 o = (li11 > 0.0f) ? (ac11 / li11) : float4(0.0f);
            const float4 g = ((device const float4 *)Gate)[qo11 + simd_lane];
            const bfloat4 ob = bfloat4(o / (1.0f + exp2(-g * l2e)));
            ((device bfloat4 *)Out_bf16)[qo11 + simd_lane] = ob;
            const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
            if (simd_lane == 0u) sg_s[1][simd_id + 8u] = hs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        x_sum[uint64_t(m0) * 16u + uint64_t(kvh * 8u + tid)] = sg_s[0][tid * 2u] + sg_s[0][tid * 2u + 1u];
        if (has_m1) {
            x_sum[uint64_t(m1) * 16u + uint64_t(kvh * 8u + tid)] = sg_s[1][tid * 2u] + sg_s[1][tid * 2u + 1u];
        }
    }
}

kernel void mg_attn_gqa16_split(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *part_o   [[buffer(3)]],
    device float        *part_ml  [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    const uint is_q4 = p.u[7];

    const uint qh = gid.x * 4u + simd_id;
    const uint m = gid.y;
    const uint sp = gid.z;
    if (qh >= 32u || m >= M || sp >= num_splits) return;

    const uint kvh = qh >> 4;
    const uint cur_pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[m]) : (base_pos + m);
    const uint start_p = (is_sliding != 0u && cur_pos >= 2047u) ? (cur_pos - 2047u) : 0u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t q_off4 = (uint64_t(m) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 q4 = ((device const float4 *)Q)[q_off4 + simd_lane];
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = float4(0.0f);

    if (use_tree_mask == 0u) {
        const uint total_keys = cur_pos - start_p + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        for (uint step = k_beg; step < k_end; ++step) {
            const uint kp = start_p + step;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    } else {
        const uint pref_keys = (start_p < base_pos) ? (base_pos - start_p) : 0u;
        const uint total_keys = pref_keys + M;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        const uint msk = tree_msk[m];
        for (uint step = k_beg; step < k_end; ++step) {
            uint slot;
            if (step < pref_keys) {
                const uint kp = start_p + step;
                slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            } else {
                const uint j = step - pref_keys;
                if (((msk >> j) & 1u) == 0u) continue;
                slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            }
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)K_cache)[kv_off4 + simd_lane]);
            const float score = simd_sum(dot(q4, k4)) * scale_log2;
            const float m_new = max(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
            const float beta = exp2(score - m_new);
            const float4 v4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, simd_lane) : float4(((device const bfloat4 *)V_cache)[kv_off4 + simd_lane]);
            acc = fma(v4, beta, acc * alpha);
            l_i = fma(l_i, alpha, beta);
            m_i = m_new;
        }
    }

    const uint64_t idx = (uint64_t(m) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
    ((device float4 *)part_o)[idx * 32u + simd_lane] = acc;
    if (simd_lane == 0u) {
        part_ml[idx * 2u] = m_i;
        part_ml[idx * 2u + 1u] = l_i;
    }
}

kernel void mg_attn_gqa16_merge_gate(
    device const float *part_o   [[buffer(0)]],
    device const float *part_ml  [[buffer(1)]],
    device const float *Gate     [[buffer(2)]],
    device bfloat      *Out_bf16 [[buffer(3)]],
    device float       *x_sum    [[buffer(4)]],
    device bfloat      *x_t16    [[buffer(5)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint num_splits = p.u[1];
    const uint skip_ob = p.u[2];
    const uint no_t16 = p.u[3];
    threadgroup float sg_s[2];
    const uint grp = gid.x;
    const uint qh = grp * 2u + simd_id;
    const uint m = gid.y;
    if (qh >= 32u || m >= M) return;

    const uint64_t base_idx = (uint64_t(m) * 32u + uint64_t(qh)) * uint64_t(num_splits);
    device const float2 *ml2 = reinterpret_cast<device const float2 *>(part_ml) + base_idx;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float2 ml = ml2[sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float4 o_sum = float4(0.0f);
    float l_sum = 0.0f;
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float2 ml = ml2[sp];
        if (ml.y > 0.0f) {
            const float w = exp2(ml.x - m_max);
            o_sum = fma(((device const float4 *)part_o)[(base_idx + sp) * 32u + simd_lane], w, o_sum);
            l_sum = fma(ml.y, w, l_sum);
        }
    }
    const float4 o_norm = (l_sum > 0.0f) ? (o_sum / l_sum) : float4(0.0f);
    const uint64_t q_off4 = (uint64_t(m) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 g4 = ((device const float4 *)Gate)[q_off4 + simd_lane];
    const float4 sig = 1.0f / (1.0f + exp2(-g4 * 1.4426950408889634f));
    const bfloat4 ob = bfloat4(o_norm * sig);
    if (skip_ob == 0u) ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    const uint t16_tot = (no_t16 == 0u) ? ((M >= 2u && M <= 16u) ? M : 0u) : ((no_t16 >= 2u && no_t16 <= 16u) ? no_t16 : 0u);
    const uint t16_row = (no_t16 >= 2u) ? (p.u[4] + m) : m;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    if (t16_tot != 0u) {
        const uint col = qh * 128u + simd_lane * 4u;
        t16_k64_store_bf4_m16(x_t16, t16_row, col, 4096u, ob);
        if (t16_row == 0u && t16_tot < padM) {
            for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
        }
    }
    const float hs = simd_sum((float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w)));
    if (simd_lane == 0u) sg_s[simd_id] = hs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        x_sum[uint64_t(m) * 16u + uint64_t(grp)] = sg_s[0] + sg_s[1];
        if (t16_tot != 0u && t16_tot < padM && t16_row == 0u) {
            for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16u + uint64_t(grp)] = 0.0f;
        }
    }
}

kernel void mg_argmax_p1(
    device const float *Logits   [[buffer(0)]],
    device float       *part_val [[buffer(1)]],
    device uint        *part_idx [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint V = p.u[1];
    const uint bid = gid.x;
    const uint m = gid.y;
    if (m >= M) return;

    const uint chunk = (V + 255u) / 256u;
    const uint beg = bid * chunk;
    const uint end = min(beg + chunk, V);
    device const float *row = Logits + uint64_t(m) * uint64_t(V);

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint idx = beg + tid; idx < end; idx += 256u) {
        const float v = row[idx];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(bv, offset);
        const uint oi = simd_shuffle_down(bi, offset);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = bv; sg_i[simd_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sg_v[0];
        uint fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        part_val[uint64_t(m) * 256u + uint64_t(bid)] = fv;
        part_idx[uint64_t(m) * 256u + uint64_t(bid)] = fi;
    }
}

kernel void mg_argmax_p2(
    device const float *part_val [[buffer(0)]],
    device const uint  *part_idx [[buffer(1)]],
    device uint        *out_tok  [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    if (gid >= M) return;
    const uint n_parts = (p.u[2] > 0u) ? p.u[2] : 256u;
    const uint64_t row_off = uint64_t(gid) * uint64_t(n_parts);

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint k = tid; k < n_parts; k += 256u) {
        const float v = part_val[row_off + uint64_t(k)];
        const uint idx = part_idx[row_off + uint64_t(k)];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(bv, offset);
        const uint oi = simd_shuffle_down(bi, offset);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (simd_lane == 0u) { sg_v[simd_id] = bv; sg_i[simd_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sg_v[0];
        uint fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        out_tok[gid] = fi;
    }
}

inline void cmp_swap_desc(thread float &va, thread uint &ia, thread float &vb, thread uint &ib) {
    if (vb > va || (vb == va && ib < ia)) {
        float tv = va; va = vb; vb = tv;
        uint ti = ia; ia = ib; ib = ti;
    }
}

kernel void mg_top16_p1(
    device const float *Logits   [[buffer(0)]],
    device float       *part_val [[buffer(1)]],
    device uint        *part_idx [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    const uint V = p.u[1];
    const uint bid = gid.x;
    const uint row_i = gid.y;
    if (row_i >= P) return;

    const uint chunk = (V + 255u) / 256u;
    const uint beg = bid * chunk;
    const uint end = min(beg + chunk, V);
    device const float *row = Logits + uint64_t(row_i) * uint64_t(V);

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    uint  i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu, i3 = 0xFFFFFFFFu;
    const uint idx0 = beg + tid;
    if (idx0 < end) { v0 = row[idx0]; i0 = idx0; }
    const uint idx1 = idx0 + 256u;
    if (idx1 < end) { v1 = row[idx1]; i1 = idx1; }
    const uint idx2 = idx0 + 512u;
    if (idx2 < end) { v2 = row[idx2]; i2 = idx2; }
    const uint idx3 = idx0 + 768u;
    if (idx3 < end) { v3 = row[idx3]; i3 = idx3; }
    cmp_swap_desc(v0, i0, v1, i1);
    cmp_swap_desc(v2, i2, v3, i3);
    cmp_swap_desc(v0, i0, v2, i2);
    cmp_swap_desc(v1, i1, v3, i3);
    cmp_swap_desc(v1, i1, v2, i2);

    threadgroup float s_v[8][16];
    threadgroup uint  s_i[8][16];

    for (uint r = 0u; r < 16u; ++r) {
        float bv = v0;
        uint  bi = i0;
        uint  bl = simd_lane;
        #pragma unroll
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint  oi = simd_shuffle_down(bi, offset);
            const uint  ol = simd_shuffle_down(bl, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
        }
        const uint win_lane = simd_broadcast_first(bl);
        if (simd_lane == 0u) {
            s_v[simd_id][r] = bv;
            s_i[simd_id][r] = bi;
        }
        if (simd_lane == win_lane) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = -INFINITY; i3 = 0xFFFFFFFFu;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const uint64_t out_base = (uint64_t(row_i) * 256u + uint64_t(bid)) * 16u;
        uint p8 = 0u;
        float v8 = (simd_lane < 8u) ? s_v[simd_lane][0] : -INFINITY;
        uint  i8 = (simd_lane < 8u) ? s_i[simd_lane][0] : 0xFFFFFFFFu;
        for (uint r = 0u; r < 16u; ++r) {
            float bv = v8;
            uint  bi = i8;
            uint  bl = simd_lane;
            #pragma unroll
            for (uint offset = 4u; offset > 0u; offset >>= 1) {
                const float ov = simd_shuffle_down(bv, offset);
                const uint  oi = simd_shuffle_down(bi, offset);
                const uint  ol = simd_shuffle_down(bl, offset);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            }
            const uint win_l = simd_broadcast_first(bl);
            if (simd_lane == 0u) {
                part_val[out_base + r] = bv;
                part_idx[out_base + r] = bi;
            }
            if (simd_lane == win_l && simd_lane < 8u) {
                p8 += 1u;
                if (p8 < 16u) { v8 = s_v[simd_lane][p8]; i8 = s_i[simd_lane][p8]; }
                else { v8 = -INFINITY; i8 = 0xFFFFFFFFu; }
            }
        }
    }
}

kernel void mg_top16_p2(
    device const float *part_val [[buffer(0)]],
    device const uint  *part_idx [[buffer(1)]],
    device float       *top_val  [[buffer(2)]],
    device uint        *top_idx  [[buffer(3)]],
    constant MGParams  &p        [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    if (gid >= P) return;

    const uint64_t in_base = (uint64_t(gid) * 256u + uint64_t(tid)) * 16u;
    uint ptr = 0u;
    float cur_v = part_val[in_base];
    uint  cur_i = part_idx[in_base];

    threadgroup float s_v[8][16];
    threadgroup uint  s_i[8][16];

    for (uint r = 0u; r < 16u; ++r) {
        float bv = cur_v;
        uint  bi = cur_i;
        uint  bl = simd_lane;
        #pragma unroll
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint  oi = simd_shuffle_down(bi, offset);
            const uint  ol = simd_shuffle_down(bl, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
        }
        const uint win_lane = simd_broadcast_first(bl);
        if (simd_lane == 0u) {
            s_v[simd_id][r] = bv;
            s_i[simd_id][r] = bi;
        }
        if (simd_lane == win_lane) {
            ptr += 1u;
            if (ptr < 16u) { cur_v = part_val[in_base + ptr]; cur_i = part_idx[in_base + ptr]; }
            else { cur_v = -INFINITY; cur_i = 0xFFFFFFFFu; }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const uint64_t out_base = uint64_t(gid) * 16u;
        uint p8 = 0u;
        float v8 = (simd_lane < 8u) ? s_v[simd_lane][0] : -INFINITY;
        uint  i8 = (simd_lane < 8u) ? s_i[simd_lane][0] : 0xFFFFFFFFu;
        for (uint r = 0u; r < 16u; ++r) {
            float bv = v8;
            uint  bi = i8;
            uint  bl = simd_lane;
            #pragma unroll
            for (uint offset = 4u; offset > 0u; offset >>= 1) {
                const float ov = simd_shuffle_down(bv, offset);
                const uint  oi = simd_shuffle_down(bi, offset);
                const uint  ol = simd_shuffle_down(bl, offset);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            }
            const uint win_l = simd_broadcast_first(bl);
            if (simd_lane == 0u) {
                top_val[out_base + r] = bv;
                top_idx[out_base + r] = bi;
            }
            if (simd_lane == win_l && simd_lane < 8u) {
                p8 += 1u;
                if (p8 < 16u) { v8 = s_v[simd_lane][p8]; i8 = s_i[simd_lane][p8]; }
                else { v8 = -INFINITY; i8 = 0xFFFFFFFFu; }
            }
        }
    }
}

kernel void mg_draft_conv_dyn(
    device const float  *inp      [[buffer(0)]],
    device const float  *dyn      [[buffer(1)]],
    device const bfloat *base_k   [[buffer(2)]],
    device float        *stream   [[buffer(3)]],
    device bfloat       *out_bf16 [[buffer(4)]],
    device float        *x_sum    [[buffer(5)]],
    device bfloat       *x_t16    [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint R = p.u[0];
    const uint H = p.u[1];
    const uint stage = p.u[2];
    const uint gs64_mode = p.u[3];
    const uint skip_ob = p.u[4];
    const uint no_t16 = p.u[5];
    const uint groups = H >> 8;
    const uint g = gid.x;
    const uint r = gid.y;
    threadgroup float sg_s[8];
    if (r >= R || g >= groups) return;

    const uint c = (g << 8) + tid;
    const uint64_t idx = uint64_t(r) * uint64_t(H) + uint64_t(c);

    if (stage == 2u) {

        const bfloat ob = out_bf16[idx];
        const bool emit_t16 = (no_t16 == 0u) && (R >= 2u && R <= 16u);
        const uint padR = (R <= 8u) ? 8u : 16u;
        if (emit_t16) {
            x_t16[t16_k64_flat_idx_m16(r, c, H)] = ob;
            if (r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_t16[t16_k64_flat_idx_m16(zr, c, H)] = bfloat(0.0f);
            }
        }
        const float s = simd_sum(float(ob));
        if (simd_lane == 0u) sg_s[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gs64_mode != 0u) {
            if (tid < 4u) {
                x_sum[uint64_t(r) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] =
                    sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
                if (emit_t16 && r == 0u && R < padR) {
                    for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] = 0.0f;
                }
            }
        } else if (tid == 0u) {
            x_sum[uint64_t(r) * uint64_t(groups) + uint64_t(g)] =
                ((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) +
                ((sg_s[4] + sg_s[5]) + (sg_s[6] + sg_s[7]));
            if (emit_t16 && r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups) + uint64_t(g)] = 0.0f;
            }
        }
        return;
    }

    const uint cg = c >> 4;
    const uint dyn_groups = H >> 4;

    const uint64_t bk0 = uint64_t(stage * 2u) * uint64_t(H) + uint64_t(c);
    const uint64_t bk1 = uint64_t(stage * 2u + 1u) * uint64_t(H) + uint64_t(c);
    const uint64_t dn0 = uint64_t((r * 2u + stage) * 2u) * uint64_t(dyn_groups) + uint64_t(cg);
    const uint64_t dn1 = uint64_t((r * 2u + stage) * 2u + 1u) * uint64_t(dyn_groups) + uint64_t(cg);

    const uint blockR = p.u[6];
    const uint local_r = (blockR > 0u) ? (r % blockR) : r;

    const float w0 = float(base_k[bk0]) + dyn[dn0];
    float acc = w0 * inp[uint64_t(r) * uint64_t(H) + uint64_t(c)];
    if (local_r >= 1u) {
        const float w1 = float(base_k[bk1]) + dyn[dn1];
        acc = fma(w1, inp[uint64_t(r - 1u) * uint64_t(H) + uint64_t(c)], acc);
    }

    if (stage == 0u) {
        const bfloat ob = bfloat(acc);
        if (skip_ob == 0u) out_bf16[idx] = ob;
        const bool emit_t16 = (no_t16 == 0u) && (R >= 2u && R <= 16u);
        const uint padR = (R <= 8u) ? 8u : 16u;
        if (emit_t16) {
            x_t16[t16_k64_flat_idx_m16(r, c, H)] = ob;
            if (r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_t16[t16_k64_flat_idx_m16(zr, c, H)] = bfloat(0.0f);
            }
        }
        const float s = simd_sum(float(ob));
        if (simd_lane == 0u) sg_s[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gs64_mode != 0u) {
            if (tid < 4u) {
                x_sum[uint64_t(r) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] =
                    sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
                if (emit_t16 && r == 0u && R < padR) {
                    for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups << 2) + uint64_t((g << 2) + tid)] = 0.0f;
                }
            }
        } else if (tid == 0u) {
            x_sum[uint64_t(r) * uint64_t(groups) + uint64_t(g)] =
                ((sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3])) +
                ((sg_s[4] + sg_s[5]) + (sg_s[6] + sg_s[7]));
            if (emit_t16 && r == 0u && R < padR) {
                for (uint zr = R; zr < padR; ++zr) x_sum[uint64_t(zr) * uint64_t(groups) + uint64_t(g)] = 0.0f;
            }
        }
    } else {
        stream[idx] += acc;
    }
}

kernel void mg_draft_conv1_res_rmsnorm(
    device const float  *inp      [[buffer(0)]],
    device const float  *dyn      [[buffer(1)]],
    device const bfloat *base_k   [[buffer(2)]],
    device float        *stream   [[buffer(3)]],
    device const bfloat *w_norm   [[buffer(4)]],
    device bfloat       *out_bf16 [[buffer(5)]],
    device float        *out_f32  [[buffer(6)]],
    device float        *x_sum    [[buffer(7)]],
    device bfloat       *x_t16    [[buffer(8)]],
    constant MGParams   &p        [[buffer(11)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint totalRows = p.u[0];
    const uint blockR    = p.u[1];
    const float eps      = as_type<float>(p.u[2]);
    const uint gs64_mode = p.u[3];
    const uint write_f32 = p.u[4];
    const uint skip_ob   = p.u[5];
    const uint row_shift = p.u[6];
    if (gid >= totalRows) return;

    const uint r = gid;
    const uint local_r = (blockR > 0u) ? (r % blockR) : r;
    const bool has_prev = (local_r >= 1u);

    const uint64_t r0 = uint64_t(r) * 1664ull;
    const uint64_t r_prev = has_prev ? (uint64_t(r - 1u) * 1664ull) : 0ull;
    device const float4  *inp_r = reinterpret_cast<device const float4 *>(inp) + r0;
    device const float4  *inp_p = reinterpret_cast<device const float4 *>(inp) + r_prev;
    device float4        *hr4   = reinterpret_cast<device float4 *>(stream) + r0;
    device const bfloat4 *bk0_4 = reinterpret_cast<device const bfloat4 *>(base_k) + 2ull * 1664ull;
    device const bfloat4 *bk1_4 = reinterpret_cast<device const bfloat4 *>(base_k) + 3ull * 1664ull;
    const uint64_t dn0_base = uint64_t((r * 2u + 1u) * 2u) * 416ull;
    const uint64_t dn1_base = uint64_t((r * 2u + 1u) * 2u + 1u) * 416ull;

    float4 reg[7];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 6u; ++i) {
        const uint idx4 = i * 256u + tid;
        const uint cg = idx4 >> 2;
        const float4 w0 = float4(bk0_4[idx4]) + dyn[dn0_base + uint64_t(cg)];
        float4 acc = w0 * inp_r[idx4];
        if (has_prev) {
            const float4 w1 = float4(bk1_4[idx4]) + dyn[dn1_base + uint64_t(cg)];
            acc = fma(w1, inp_p[idx4], acc);
        }
        const float4 hn = hr4[idx4] + acc;
        hr4[idx4] = hn;
        reg[i] = hn;
        sum_sq = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq))));
    }
    if (tid < 128u) {
        const uint idx4 = 1536u + tid;
        const uint cg = idx4 >> 2;
        const float4 w0 = float4(bk0_4[idx4]) + dyn[dn0_base + uint64_t(cg)];
        float4 acc = w0 * inp_r[idx4];
        if (has_prev) {
            const float4 w1 = float4(bk1_4[idx4]) + dyn[dn1_base + uint64_t(cg)];
            acc = fma(w1, inp_p[idx4], acc);
        }
        const float4 hn = hr4[idx4] + acc;
        hr4[idx4] = hn;
        reg[6] = hn;
        sum_sq = fma(hn.x, hn.x, fma(hn.y, hn.y, fma(hn.z, hn.z, fma(hn.w, hn.w, sum_sq))));
    }

    if (row_shift != 0u && local_r == 0u) return;

    const uint slot_i = (blockR > 0u) ? (r / blockR) : 0u;
    const uint dst_r = (row_shift != 0u) ? (r - slot_i - 1u) : r;
    const uint normM = (row_shift != 0u) ? (totalRows - ((blockR > 0u) ? (totalRows / blockR) : 1u)) : totalRows;

    threadgroup float sg_buf[8];
    const float s = simd_sum(sum_sq);
    if (simd_lane == 0u) sg_buf[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum((simd_lane < 8u) ? sg_buf[simd_lane] : 0.0f);
    const float inv = rsqrt(tot * (1.0f / 6656.0f) + eps);

    const uint64_t dst0 = uint64_t(dst_r) * 1664ull;
    device const bfloat4 *wn4 = reinterpret_cast<device const bfloat4 *>(w_norm);
    device bfloat4       *ob4 = reinterpret_cast<device bfloat4 *>(out_bf16) + dst0;
    device float4        *of4 = reinterpret_cast<device float4 *>(out_f32) + dst0;

    if (normM > 1u) {
        const bool emit_t16 = (normM <= 16u) && (p.u[7] == 0u);
        const uint padM = (normM <= 8u) ? 8u : 16u;
        threadgroup float sg_gsum[7][8];

        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx4 = i * 256u + tid;
            const uint col = idx4 << 2;
            const float4 y = (reg[i] * inv) * float4(wn4[idx4]);
            const bfloat4 ov = bfloat4(y);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (write_f32 != 0u) of4[idx4] = y;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, dst_r, col, 6656u, ov);
                if (dst_r == 0u && normM < padM) {
                    for (uint zr = normM; zr < padM; ++zr) {
                        t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                    }
                }
            }
            if (gs64_mode != 0u) {
                float s16 = (float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w));
                s16 += simd_shuffle_xor(s16, 1u);
                s16 += simd_shuffle_xor(s16, 2u);
                s16 += simd_shuffle_xor(s16, 4u);
                s16 += simd_shuffle_xor(s16, 8u);
                if ((simd_lane & 15u) == 0u) {
                    const uint g64 = (i << 4) + (simd_id << 1) + (simd_lane >> 4);
                    x_sum[uint64_t(dst_r) * 104ull + uint64_t(g64)] = s16;
                    if (emit_t16 && dst_r == 0u && normM < padM) {
                        for (uint zr = normM; zr < padM; ++zr) {
                            x_sum[uint64_t(zr) * 104ull + uint64_t(g64)] = 0.0f;
                        }
                    }
                }
            } else {
                const float gs = simd_sum((float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w)));
                if (simd_lane == 0u) sg_gsum[i][simd_id] = gs;
            }
        }
        if (tid < 128u) {
            const uint idx4 = 1536u + tid;
            const uint col = idx4 << 2;
            const float4 y = (reg[6] * inv) * float4(wn4[idx4]);
            const bfloat4 ov = bfloat4(y);
            if (skip_ob == 0u) ob4[idx4] = ov;
            if (write_f32 != 0u) of4[idx4] = y;
            if (emit_t16) {
                t16_k64_store_bf4_m16(x_t16, dst_r, col, 6656u, ov);
                if (dst_r == 0u && normM < padM) {
                    for (uint zr = normM; zr < padM; ++zr) {
                        t16_k64_store_bf4_m16(x_t16, zr, col, 6656u, bfloat4(0.0bf));
                    }
                }
            }
            if (gs64_mode != 0u) {
                float s16 = (float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w));
                s16 += simd_shuffle_xor(s16, 1u);
                s16 += simd_shuffle_xor(s16, 2u);
                s16 += simd_shuffle_xor(s16, 4u);
                s16 += simd_shuffle_xor(s16, 8u);
                if ((simd_lane & 15u) == 0u) {
                    const uint g64 = 96u + (simd_id << 1) + (simd_lane >> 4);
                    x_sum[uint64_t(dst_r) * 104ull + uint64_t(g64)] = s16;
                    if (emit_t16 && dst_r == 0u && normM < padM) {
                        for (uint zr = normM; zr < padM; ++zr) {
                            x_sum[uint64_t(zr) * 104ull + uint64_t(g64)] = 0.0f;
                        }
                    }
                }
            } else {
                const float gs = simd_sum((float(ov.x) + float(ov.y)) + (float(ov.z) + float(ov.w)));
                if (simd_lane == 0u) sg_gsum[6][simd_id] = gs;
            }
        }
        if (gs64_mode == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 26u) {
                const uint ii = tid >> 2;
                const uint sg0 = (tid & 3u) << 1;
                x_sum[uint64_t(dst_r) * 26ull + uint64_t(tid)] = sg_gsum[ii][sg0] + sg_gsum[ii][sg0 + 1u];
                if (emit_t16 && dst_r == 0u && normM < padM) {
                    for (uint zr = normM; zr < padM; ++zr) {
                        x_sum[uint64_t(zr) * 26ull + uint64_t(tid)] = 0.0f;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 6u; ++i) {
            const uint idx4 = i * 256u + tid;
            const float4 y = (reg[i] * inv) * float4(wn4[idx4]);
            if (skip_ob == 0u) ob4[idx4] = bfloat4(y);
            if (write_f32 != 0u) of4[idx4] = y;
        }
        if (tid < 128u) {
            const uint idx4 = 1536u + tid;
            const float4 y = (reg[6] * inv) * float4(wn4[idx4]);
            if (skip_ob == 0u) ob4[idx4] = bfloat4(y);
            if (write_f32 != 0u) of4[idx4] = y;
        }
    }
}

kernel void mg_draft_qnorm_rope(
    device float        *Q      [[buffer(0)]],
    device const bfloat *q_norm [[buffer(1)]],
    constant MGParams   &p      [[buffer(11)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    const uint R = p.u[0];
    const uint base_pos = p.u[1];
    const float eps = as_type<float>(p.u[2]);
    const float theta = as_type<float>(p.u[3]);
    const uint qh = gid.x;
    const uint r = gid.y;
    if (qh >= 32u || r >= R) return;

    const uint64_t off = uint64_t(r) * 4096u + uint64_t(qh) * 128u;
    float a = Q[off + tid];
    float b = Q[off + tid + 64u];

    threadgroup float sg_buf[2];
    float sq = simd_sum(a * a + b * b);
    if (simd_lane == 0u) sg_buf[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sg_buf[0] + sg_buf[1]) * (1.0f / 128.0f) + eps);
    a = a * inv * float(q_norm[tid]);
    b = b * inv * float(q_norm[tid + 64u]);

    const float inv_freq = exp(-log(theta) * (float(tid * 2u) / 128.0f));
    const float ang = float(base_pos + r) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    Q[off + tid] = a * cs - b * sn;
    Q[off + tid + 64u] = b * cs + a * sn;
}

kernel void mg_draft_knorm_rope_kv(
    device const float  *K_in    [[buffer(0)]],
    device const float  *V_in    [[buffer(1)]],
    device const bfloat *k_norm  [[buffer(2)]],
    device bfloat       *K_dst   [[buffer(3)]],
    device bfloat       *V_dst   [[buffer(4)]],
    constant MGParams   &p       [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint T = p.u[0];
    const uint base_pos = p.u[1];
    const uint use_ring = p.u[2];
    const float eps = as_type<float>(p.u[3]);
    const float theta = as_type<float>(p.u[4]);
    const uint kvh = gid.x;
    const uint r = gid.y;
    if (kvh >= 8u || r >= T) return;

    const uint64_t src_off = uint64_t(r) * 1024u + uint64_t(kvh) * 128u;
    float a = K_in[src_off + tid];
    float b = K_in[src_off + tid + 64u];

    threadgroup float sg_buf[2];
    float sq = simd_sum(a * a + b * b);
    if (simd_lane == 0u) sg_buf[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sg_buf[0] + sg_buf[1]) * (1.0f / 128.0f) + eps);
    a = a * inv * float(k_norm[tid]);
    b = b * inv * float(k_norm[tid + 64u]);

    const float inv_freq = exp(-log(theta) * (float(tid * 2u) / 128.0f));
    const float ang = float(base_pos + r) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    const float ra = a * cs - b * sn;
    const float rb = b * cs + a * sn;

    const uint slot = (use_ring != 0u) ? ((base_pos + r) & 2047u) : r;
    const uint64_t dst_off = uint64_t(slot) * 1024u + uint64_t(kvh) * 128u;
    K_dst[dst_off + tid] = bfloat(ra);
    K_dst[dst_off + tid + 64u] = bfloat(rb);
    V_dst[dst_off + tid] = bfloat(V_in[src_off + tid]);
    V_dst[dst_off + tid + 64u] = bfloat(V_in[src_off + tid + 64u]);
}

kernel void mg_draft_attn_gqa4(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_ring   [[buffer(1)]],
    device const bfloat *V_ring   [[buffer(2)]],
    device const bfloat *K_blk    [[buffer(3)]],
    device const bfloat *V_blk    [[buffer(4)]],
    device bfloat       *Out_bf16 [[buffer(5)]],
    device float        *x_sum    [[buffer(6)]],
    device bfloat       *x_t16    [[buffer(7)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint R = p.u[0];
    const uint anchor_pos = p.u[1];
    const uint ctx_len = p.u[2];
    const uint gs64_mode = p.u[3];
    const uint t16_tot = p.u[4];
    const uint t16_row_base = p.u[5];
    const uint skip_ob = p.u[6];
    const uint kvh = gid.x;
    const uint qh = kvh * 4u + simd_id;
    const uint r = gid.y;
    threadgroup bfloat4 sK[8][32];
    threadgroup bfloat4 sV[8][32];
    threadgroup float sg_s[4];
    if (kvh >= 8u || r >= R) return;

    const uint q_pos = anchor_pos + r;
    const uint start_p = (q_pos >= 2047u) ? (q_pos - 2047u) : 0u;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const uint64_t q_off4 = (uint64_t(r) * 4096u + uint64_t(qh) * 128u) >> 2;
    const float4 q4 = ((device const float4 *)Q)[q_off4 + simd_lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = float4(0.0f);

    if (ctx_len > start_p) {
        const uint ring_keys = ctx_len - start_p;
        const uint ld_s0 = tid >> 5;
        const uint ld_l  = tid & 31u;
        device const bfloat4 *Kr4 = (device const bfloat4 *)K_ring;
        device const bfloat4 *Vr4 = (device const bfloat4 *)V_ring;
        for (uint step_blk = 0u; step_blk < ring_keys; step_blk += 8u) {
            const uint blk_len = min(8u, ring_keys - step_blk);
            if (ld_s0 < blk_len) {
                const uint slot = (start_p + step_blk + ld_s0) & 2047u;
                const uint64_t off4 = (uint64_t(slot) * 1024u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s0][ld_l] = Kr4[off4 + ld_l];
                sV[ld_s0][ld_l] = Vr4[off4 + ld_l];
            }
            const uint ld_s1 = ld_s0 + 4u;
            if (ld_s1 < blk_len) {
                const uint slot = (start_p + step_blk + ld_s1) & 2047u;
                const uint64_t off4 = (uint64_t(slot) * 1024u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s1][ld_l] = Kr4[off4 + ld_l];
                sV[ld_s1][ld_l] = Vr4[off4 + ld_l];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[8];
            float mx = m_i;
            for (uint b = 0u; b < blk_len; ++b) {
                const float s = simd_sum(dot(q4, float4(sK[b][simd_lane]))) * scale_log2;
                sc[b] = s;
                mx = max(mx, s);
            }
            const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mx);
            acc *= a; l_i *= a; m_i = mx;
            for (uint b = 0u; b < blk_len; ++b) {
                const float bt = exp2(sc[b] - mx);
                acc = fma(float4(sV[b][simd_lane]), bt, acc);
                l_i += bt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint b = 0u; b < R; ++b) {
        const uint64_t kv_off4 = (uint64_t(b) * 1024u + uint64_t(kvh) * 128u) >> 2;
        const float4 k4 = float4(((device const bfloat4 *)K_blk)[kv_off4 + simd_lane]);
        const float score = simd_sum(dot(q4, k4)) * scale_log2;
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
        const float beta = exp2(score - m_new);
        const float4 v4 = float4(((device const bfloat4 *)V_blk)[kv_off4 + simd_lane]);
        acc = fma(v4, beta, acc * alpha);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
    }

    const float4 o_norm = (l_i > 0.0f) ? (acc / l_i) : float4(0.0f);
    const bfloat4 ob = bfloat4(o_norm);
    if (skip_ob == 0u) ((device bfloat4 *)Out_bf16)[q_off4 + simd_lane] = ob;
    const uint eff_tot = (t16_tot >= 2u && t16_tot <= 16u) ? t16_tot : 0u;
    const uint padR = (eff_tot <= 8u) ? 8u : 16u;
    const uint t16_row = t16_row_base + r;
    const bool do_zero = (eff_tot != 0u && eff_tot < padR && t16_row == 0u);
    if (eff_tot != 0u) {
        const uint col = qh * 128u + simd_lane * 4u;
        t16_k64_store_bf4_m16(x_t16, t16_row, col, 4096u, ob);
        if (do_zero) {
            for (uint zr = eff_tot; zr < padR; ++zr) {
                t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
            }
        }
    }
    const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (gs64_mode != 0u) {
        const float s64 = simd16_sum(elem_s);
        if ((simd_lane & 15u) == 0u) {
            const uint half_id = simd_lane >> 4;
            x_sum[uint64_t(r) * 64u + uint64_t(qh * 2u + half_id)] = s64;
            if (do_zero) {
                for (uint zr = eff_tot; zr < padR; ++zr) {
                    x_sum[uint64_t(zr) * 64u + uint64_t(qh * 2u + half_id)] = 0.0f;
                }
            }
        }
    } else {
        const float hs = simd_sum(elem_s);
        if (simd_lane == 0u) sg_s[simd_id] = hs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u) {
            x_sum[uint64_t(r) * 16u + uint64_t(kvh * 2u + tid)] = sg_s[tid * 2u] + sg_s[tid * 2u + 1u];
            if (do_zero) {
                for (uint zr = eff_tot; zr < padR; ++zr) {
                    x_sum[uint64_t(zr) * 16u + uint64_t(kvh * 2u + tid)] = 0.0f;
                }
            }
        }
    }
}

kernel void mg_draft_select_chain(
    device const float  *top_vals  [[buffer(0)]],
    device const uint   *top_ids   [[buffer(1)]],
    device const float  *P_h       [[buffer(2)]],
    device const bfloat *A_pred    [[buffer(3)]],
    device const bfloat *B_succ    [[buffer(4)]],
    device uint         *out_chain [[buffer(5)]],
    constant MGParams   &p         [[buffer(11)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    const uint anchor_tok = p.u[1];
    const uint K_top = p.u[2];
    const uint rank = p.u[3];
    const uint int8_mode = p.u[4];
    const uint v_cb = p.u[5];
    const uint rank4 = rank >> 2;

    threadgroup float cand_sc[16];
    threadgroup uint  cand_id[16];
    threadgroup uint  shared_prev;

    if (tid == 0u) {
        out_chain[0] = anchor_tok;
        shared_prev = anchor_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos_i = 0u; pos_i < P; ++pos_i) {
        const uint prev_tok = shared_prev;
        const uint j = simd_id;
        if (j < K_top) {
            const uint cand = top_ids[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(j)];
            device const float4 *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            float acc = 0.0f;
            float pair_sc;
            if (int8_mode != 0u) {
                device const char4 *A4 = (device const char4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const char4 *B4 = (device const char4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                device const half *A_sc = (device const half *)((device const uchar *)A_pred + uint64_t(v_cb) * uint64_t(rank));
                device const half *B_sc = (device const half *)((device const uchar *)B_succ + uint64_t(v_cb) * uint64_t(rank));
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc) * (float(A_sc[prev_tok]) * float(B_sc[cand]));
            } else {
                device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    const float4 ap = float4(A4[c4]) * P4[c4];
                    acc += dot(ap, float4(B4[c4]));
                }
                pair_sc = simd_sum(acc);
            }
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * uint64_t(K_top) + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_sc = -INFINITY;
            uint best_tok = 0u;
            for (uint k = 0u; k < K_top; ++k) {
                if (cand_sc[k] > best_sc) {
                    best_sc = cand_sc[k];
                    best_tok = cand_id[k];
                }
            }
            out_chain[pos_i + 1u] = best_tok;
            shared_prev = best_tok;
        }
        if (pos_i + 1u < P) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void mg_bf16_group_sum(
    device const bfloat *X     [[buffer(0)]],
    device float        *x_sum [[buffer(1)]],
    constant MGParams   &p     [[buffer(11)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint gs64_mode = p.u[2];
    const uint G = K >> 8;
    const uint g = gid.x;
    const uint m = gid.y;
    if (m >= M || g >= G) return;

    device const bfloat4 *X4 = (device const bfloat4 *)X + (uint64_t(m) * uint64_t(K >> 2)) + uint64_t(g << 6);
    const bfloat4 v0 = X4[tid * 2u];
    const bfloat4 v1 = X4[tid * 2u + 1u];
    const float s = (float(v0.x) + float(v0.y) + float(v0.z) + float(v0.w))
                  + (float(v1.x) + float(v1.y) + float(v1.z) + float(v1.w));
    if (gs64_mode != 0u) {
        const float s64 = simd8_sum(s);
        if ((tid & 7u) == 0u) {
            x_sum[uint64_t(m) * uint64_t(G << 2) + uint64_t((g << 2) + (tid >> 3))] = s64;
        }
    } else {
        const float tot = simd_sum(s);
        if (tid == 0u) {
            x_sum[uint64_t(m) * uint64_t(G) + uint64_t(g)] = tot;
        }
    }
}

kernel void mg_splitk_reduce_f32(
    device const float *Part [[buffer(0)]],
    device float       *Y    [[buffer(1)]],
    constant MGParams  &p    [[buffer(11)]],
    uint gid                 [[thread_position_in_grid]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint SK = p.u[2];
    const uint apply_softcap = p.u[3];
    const float mult = as_type<float>(p.u[4]);
    const float softcap = as_type<float>(p.u[5]);
    const uint total4 = (M * N) >> 2;
    if (gid >= total4) return;

    device const float4 *P4 = (device const float4 *)Part;
    float4 s;
    if (SK == 8u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t g0 = uint64_t(gid);
        s = ((P4[g0] + P4[t + g0]) + (P4[2u * t + g0] + P4[3u * t + g0])) +
            ((P4[4u * t + g0] + P4[5u * t + g0]) + (P4[6u * t + g0] + P4[7u * t + g0]));
    } else if (SK == 4u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t g0 = uint64_t(gid);
        s = (P4[g0] + P4[t + g0]) + (P4[2u * t + g0] + P4[3u * t + g0]);
    } else if (SK == 2u) {
        s = P4[uint64_t(gid)] + P4[uint64_t(total4) + uint64_t(gid)];
    } else {
        s = float4(0.0f);
        for (uint sk = 0u; sk < SK; ++sk) {
            s += P4[uint64_t(sk) * uint64_t(total4) + uint64_t(gid)];
        }
    }
    if (apply_softcap != 0u) {
        s = softcap * tanh(clamp((s * mult) / softcap, -20.0f, 20.0f));
    }
    ((device float4 *)Y)[gid] = s;
}

kernel void mg_splitk_reduce_multi(
    device const float        *Part  [[buffer(0)]],
    device const MGLinearDesc *descs [[buffer(1)]],
    device float              *Y0    [[buffer(2)]],
    device float              *Y1    [[buffer(3)]],
    device float              *Y2    [[buffer(4)]],
    device float              *Y3    [[buffer(5)]],
    constant MGParams         &p     [[buffer(11)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint M = p.u[0];
    const uint n_projs = p.u[1];
    const uint desc_base = p.u[2];
    const uint SK = p.u[3];

    const uint n0 = descs[desc_base + 0u].N;
    const uint n1 = (n_projs > 1u) ? descs[desc_base + 1u].N : 0u;
    const uint n2 = (n_projs > 2u) ? descs[desc_base + 2u].N : 0u;
    const uint n3 = (n_projs > 3u) ? descs[desc_base + 3u].N : 0u;
    const uint N_tot = n0 + n1 + n2 + n3;
    const uint row_tot4 = N_tot >> 2;
    const uint c4 = gid.x;
    const uint gm = gid.y;
    if (gm >= M || c4 >= row_tot4) return;

    const uint total4 = M * row_tot4;
    const uint elem4 = gm * row_tot4 + c4;
    const uint col = c4 << 2;

    device const float4 *P4 = (device const float4 *)Part;
    float4 s = float4(0.0f);
    for (uint sk = 0u; sk < SK; ++sk) {
        s += P4[uint64_t(sk) * uint64_t(total4) + uint64_t(elem4)];
    }

    if (col < n0) {
        ((device float4 *)Y0)[uint64_t(gm) * uint64_t(n0 >> 2) + uint64_t(c4)] = s;
    } else if (col < n0 + n1) {
        ((device float4 *)Y1)[uint64_t(gm) * uint64_t(n1 >> 2) + uint64_t((col - n0) >> 2)] = s;
    } else if (col < n0 + n1 + n2) {
        ((device float4 *)Y2)[uint64_t(gm) * uint64_t(n2 >> 2) + uint64_t((col - n0 - n1) >> 2)] = s;
    } else {
        ((device float4 *)Y3)[uint64_t(gm) * uint64_t(n3 >> 2) + uint64_t((col - n0 - n1 - n2) >> 2)] = s;
    }
}

kernel void mg_splitk_reduce_swiglu(
    device const float *Part     [[buffer(0)]],
    device bfloat      *out_bf16 [[buffer(1)]],
    device float       *x_sum    [[buffer(2)]],
    constant MGParams  &p        [[buffer(11)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint SK = p.u[2];
    const uint gs64_mode = p.u[3];
    const uint G = N >> 8;
    const uint grp = gid.x;
    const uint m = gid.y;
    if (m >= M || grp >= G) return;

    const uint total4 = (M * N) >> 2;
    const uint elem4 = m * (N >> 2) + (grp << 6) + tid;

    device const float4 *Pg4 = (device const float4 *)Part;
    device const float4 *Pu4 = Pg4 + uint64_t(SK) * uint64_t(total4);
    float4 g;
    float4 u;
    if (SK == 8u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t e0 = uint64_t(elem4);
        g = ((Pg4[e0] + Pg4[t + e0]) + (Pg4[2u * t + e0] + Pg4[3u * t + e0])) +
            ((Pg4[4u * t + e0] + Pg4[5u * t + e0]) + (Pg4[6u * t + e0] + Pg4[7u * t + e0]));
        u = ((Pu4[e0] + Pu4[t + e0]) + (Pu4[2u * t + e0] + Pu4[3u * t + e0])) +
            ((Pu4[4u * t + e0] + Pu4[5u * t + e0]) + (Pu4[6u * t + e0] + Pu4[7u * t + e0]));
    } else if (SK == 4u) {
        const uint64_t t = uint64_t(total4);
        const uint64_t e0 = uint64_t(elem4);
        g = (Pg4[e0] + Pg4[t + e0]) + (Pg4[2u * t + e0] + Pg4[3u * t + e0]);
        u = (Pu4[e0] + Pu4[t + e0]) + (Pu4[2u * t + e0] + Pu4[3u * t + e0]);
    } else {
        g = float4(0.0f);
        u = float4(0.0f);
        for (uint sk = 0u; sk < SK; ++sk) {
            const uint64_t off = uint64_t(sk) * uint64_t(total4) + uint64_t(elem4);
            g += Pg4[off];
            u += Pu4[off];
        }
    }
    const bfloat4 ob = bfloat4((g / (1.0f + exp2(-g * 1.4426950408889634f))) * u);
    ((device bfloat4 *)out_bf16)[elem4] = ob;
    const float elem_s = (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    if (gs64_mode != 0u) {
        const float s64 = simd16_sum(elem_s);
        if ((simd_lane & 15u) == 0u) {
            const uint half_id = simd_lane >> 4;
            x_sum[uint64_t(m) * uint64_t(G << 2) + uint64_t((grp << 2) + simd_id * 2u + half_id)] = s64;
        }
    } else {
        const float s = simd_sum(elem_s);
        threadgroup float sg[2];
        if (simd_lane == 0u) sg[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            x_sum[uint64_t(m) * uint64_t(G) + uint64_t(grp)] = sg[0] + sg[1];
        }
    }
}

constant float kLookupPrior[6][4][3] = {
    {{0.966f, 0.214f, 0.125f}, {0.973f, 0.307f, 0.232f}, {0.980f, 0.516f, 0.559f}, {0.979f, 0.652f, 0.732f}},
    {{0.975f, 0.249f, 0.153f}, {0.980f, 0.349f, 0.276f}, {0.985f, 0.564f, 0.614f}, {0.984f, 0.694f, 0.775f}},
    {{0.981f, 0.307f, 0.163f}, {0.985f, 0.419f, 0.292f}, {0.989f, 0.634f, 0.633f}, {0.988f, 0.753f, 0.789f}},
    {{0.987f, 0.327f, 0.220f}, {0.990f, 0.441f, 0.374f}, {0.992f, 0.655f, 0.714f}, {0.992f, 0.770f, 0.844f}},
    {{0.995f, 0.648f, 0.439f}, {0.996f, 0.750f, 0.624f}, {0.997f, 0.878f, 0.874f}, {0.997f, 0.927f, 0.937f}},
    {{0.999f, 0.955f, 0.859f}, {1.000f, 0.972f, 0.928f}, {1.000f, 0.988f, 0.982f}, {1.000f, 0.993f, 0.992f}},
};

kernel void mg_draft_select_tree(
    device const float  *top_vals    [[buffer(0)]],
    device const uint   *top_ids     [[buffer(1)]],
    device const float  *P_h         [[buffer(2)]],
    device const bfloat *A_pred      [[buffer(3)]],
    device const bfloat *B_succ      [[buffer(4)]],
    device const uint   *hist_toks   [[buffer(5)]],
    device uint         *tok_in_buf  [[buffer(6)]],
    device uint         *pos_buf     [[buffer(7)]],
    device uint         *tree_msk    [[buffer(8)]],
    device uint         *parents_buf [[buffer(9)]],
    constant MGParams   &p           [[buffer(11)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint P = p.u[0];
    const uint anchor_tok = p.u[1];
    const uint base_pos = p.u[2];
    const uint M_tree = min(p.u[3], 16u);
    const uint hist_len = min(p.u[4] & 15u, 7u);
    const uint hist_mlen_raw = (p.u[4] >> 4) & 127u;
    const uint hist_mlen = (hist_len > 0u && hist_mlen_raw < 3u) ? 3u : hist_mlen_raw;
    const uint hist_lb = (hist_mlen >= 64u) ? 5u : (hist_mlen >= 32u) ? 4u : (hist_mlen >= 16u) ? 3u :
                         (hist_mlen >= 8u) ? 2u : (hist_mlen >= 4u) ? 1u : 0u;
    const uint rank = p.u[5];
    const uint rank4 = rank >> 2;
    const uint eos1 = p.u[7];
    const uint eos2 = p.u[8];
    const uint cal_raw = p.u[9];
    const uint int8_mode = p.u[11];
    const uint v_cb = p.u[12];
    const float gamma = (cal_raw == 0u) ? 0.92f : (float(cal_raw & 0xFFu) * 0.01f);
    const float tail_k = (cal_raw == 0u) ? 2.0f : (float((cal_raw >> 8) & 0xFFu) * 0.1f);

    threadgroup uint  node_tok[16];
    threadgroup uint  node_depth[16];
    threadgroup uint  node_parent[16];
    threadgroup uint  node_mask[16];
    threadgroup float node_logp[16];
    threadgroup uint  node_on_chain[16];
    threadgroup float node_chain_lp[16];

    threadgroup uint  pool_tok[64];
    threadgroup uint  pool_par[64];
    threadgroup uint  pool_dep[64];
    threadgroup float pool_lp[64];
    threadgroup float pool_clp[64];
    threadgroup uint  pool_used[64];
    threadgroup uint  pool_sz;

    threadgroup float cand_sc[16];
    threadgroup uint  cand_id[16];
    threadgroup uint  shared_n;
    threadgroup uint  shared_u;
    threadgroup uint  shared_eff_hist[1];

    if (tid == 0u) {
        uint eh = 0u;
        const uint max_h = min(hist_len, P);
        for (uint h = 0u; h < max_h; ++h) {
            const uint htok = hist_toks[h];
            if (htok == eos1 || htok == eos2) break;
            eh++;
        }
        shared_eff_hist[0] = eh;
        node_tok[0] = anchor_tok;
        node_depth[0] = 0u;
        node_parent[0] = 0u;
        node_mask[0] = 1u;
        node_logp[0] = 0.0f;
        node_on_chain[0] = (eh > 0u) ? 1u : 0u;
        node_chain_lp[0] = 0.0f;
        pool_sz = 0u;
        shared_n = 1u;
        shared_u = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eff_hist = shared_eff_hist[0];

    for (uint iter = 0u; iter + 1u < M_tree; ++iter) {
        const uint cur_n = shared_n;
        if (cur_n >= M_tree) break;
        const uint u = shared_u;
        const bool prev_is_eos = (u < cur_n) && (node_tok[u] == eos1 || node_tok[u] == eos2);
        const bool do_score = (u < cur_n) && (node_depth[u] < P) && !prev_is_eos;

        if (do_score) {
            const uint pos_i = node_depth[u];
            const uint prev_tok = node_tok[u];
            const uint j = simd_id;
            const uint cand = top_ids[uint64_t(pos_i) * 16u + uint64_t(j)];
            device const float4 *P4 = (device const float4 *)P_h + uint64_t(pos_i) * uint64_t(rank4);
            float acc = 0.0f;
            float pair_sc;
            if (int8_mode != 0u) {
                device const char4 *A4 = (device const char4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const char4 *B4 = (device const char4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                device const half *A_sc = (device const half *)((device const uchar *)A_pred + uint64_t(v_cb) * uint64_t(rank));
                device const half *B_sc = (device const half *)((device const uchar *)B_succ + uint64_t(v_cb) * uint64_t(rank));
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc) * (float(A_sc[prev_tok]) * float(B_sc[cand]));
            } else {
                device const bfloat4 *A4 = (device const bfloat4 *)A_pred + uint64_t(prev_tok) * uint64_t(rank4);
                device const bfloat4 *B4 = (device const bfloat4 *)B_succ + uint64_t(cand) * uint64_t(rank4);
                for (uint c4 = simd_lane; c4 < rank4; c4 += 32u) {
                    acc += dot(float4(A4[c4]) * P4[c4], float4(B4[c4]));
                }
                pair_sc = simd_sum(acc);
            }
            if (simd_lane == 0u) {
                cand_sc[j] = top_vals[uint64_t(pos_i) * 16u + uint64_t(j)] + pair_sc;
                cand_id[j] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            if (do_score) {
                const uint pos_i = node_depth[u];
                const float base_lp = node_logp[u];
                const float inv_temp = (p.u[6] != 0u) ? (float(p.u[6]) * 0.01f) : 1.0f;
                const bool in16 = (simd_lane < 16u);
                const float sc_raw = in16 ? cand_sc[simd_lane] : -INFINITY;
                const uint  tok    = in16 ? cand_id[simd_lane] : eos1;
                const float sc     = in16 ? (sc_raw * inv_temp) : -INFINITY;
                const float sc_mn  = in16 ? sc : INFINITY;
                const float mx = simd_max(sc);
                const float mn = simd_min(sc_mn);
                const float ex = in16 ? exp(sc - mx) : 0.0f;
                const float sum_e = simd_sum(ex);
                const float tail_mass = tail_k * exp(mn - mx);
                const float lse = mx + log(max(sum_e + tail_mass, 1e-20f));
                const float decay = pow(gamma, float(pos_i));
                const float log_decay = log(max(decay, 1e-6f));

                bool elig = in16 && (tok != eos1) && (tok != eos2);
                if (elig) {
                    for (uint c = 1u; c < cur_n; ++c) {
                        if (node_parent[c] == u && node_tok[c] == tok) { elig = false; break; }
                    }
                }
                const uint max_fan = (pos_i == 0u) ? 4u : ((pos_i == 1u) ? 3u : 2u);
                const uint p_start = pool_sz;
                uint top0_tok = 0xFFFFFFFFu;
                for (uint f = 0u; f < max_fan; ++f) {
                    float bv = elig ? sc_raw : -INFINITY;
                    uint  bj = elig ? simd_lane : 16u;
                    #pragma unroll
                    for (uint offset = 8u; offset > 0u; offset >>= 1) {
                        const float ov = simd_shuffle_down(bv, offset);
                        const uint  oj = simd_shuffle_down(bj, offset);
                        if (ov > bv || (ov == bv && oj < bj)) { bv = ov; bj = oj; }
                    }
                    const uint win_j = simd_broadcast_first(bj);
                    if (win_j >= 16u) break;
                    const uint  win_tok = simd_shuffle(tok, ushort(win_j));
                    const float win_s   = simd_shuffle(sc, ushort(win_j));
                    if (f == 0u) top0_tok = win_tok;
                    if (tok == win_tok) elig = false;
                    if (simd_lane == 0u && pool_sz < 64u) {
                        const float lp = base_lp + (win_s - lse) + log_decay;
                        pool_tok[pool_sz] = win_tok;
                        pool_par[pool_sz] = u;
                        pool_dep[pool_sz] = pos_i + 1u;
                        pool_lp[pool_sz] = lp;
                        pool_clp[pool_sz] = -INFINITY;
                        pool_used[pool_sz] = 0u;
                        pool_sz++;
                    }
                }

                if (node_on_chain[u] != 0u && pos_i < eff_hist) {
                    const uint htok = hist_toks[pos_i];
                    const bool in_cand = simd_any(in16 && (tok == htok));
                    const uint agr = (htok == top0_tok) ? 0u : (in_cand ? 1u : 2u);
                    const uint db = (pos_i == 0u) ? 0u : (pos_i == 1u) ? 1u : (pos_i <= 3u) ? 2u : 3u;
                    const float rate = kLookupPrior[hist_lb][db][agr];
                    const float clp = node_chain_lp[u] + log(max(rate, 1e-6f));
                    if (simd_lane == 0u) {
                        uint found_pi = 64u;
                        for (uint pi = p_start; pi < pool_sz; ++pi) {
                            if (pool_tok[pi] == htok) { found_pi = pi; break; }
                        }
                        if (found_pi < 64u) {
                            pool_lp[found_pi] = max(pool_lp[found_pi], clp);
                            pool_clp[found_pi] = clp;
                        } else if (pool_sz < 64u) {
                            bool exists = false;
                            for (uint c = 1u; c < cur_n; ++c) {
                                if (node_parent[c] == u && node_tok[c] == htok) { exists = true; break; }
                            }
                            if (!exists) {
                                pool_tok[pool_sz] = htok;
                                pool_par[pool_sz] = u;
                                pool_dep[pool_sz] = pos_i + 1u;
                                pool_lp[pool_sz] = clp;
                                pool_clp[pool_sz] = clp;
                                pool_used[pool_sz] = 0u;
                                pool_sz++;
                            }
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint p_sz = pool_sz;
            float blp = -INFINITY;
            uint  bpi = 64u;
            if (simd_lane < p_sz && pool_used[simd_lane] == 0u) {
                blp = pool_lp[simd_lane];
                bpi = simd_lane;
            }
            const uint pi1 = simd_lane + 32u;
            if (pi1 < p_sz && pool_used[pi1] == 0u) {
                const float lp1 = pool_lp[pi1];
                if (lp1 > blp) { blp = lp1; bpi = pi1; }
            }
            #pragma unroll
            for (uint offset = 16u; offset > 0u; offset >>= 1) {
                const float olp = simd_shuffle_down(blp, offset);
                const uint  opi = simd_shuffle_down(bpi, offset);
                if (olp > blp || (olp == blp && opi < bpi)) { blp = olp; bpi = opi; }
            }
            if (simd_lane == 0u) {
                if (bpi < 64u) {
                    pool_used[bpi] = 1u;
                    const uint idx = shared_n;
                    const uint par = pool_par[bpi];
                    const uint dep = pool_dep[bpi];
                    const uint ptok = pool_tok[bpi];
                    node_tok[idx] = ptok;
                    node_depth[idx] = dep;
                    node_parent[idx] = par;
                    node_mask[idx] = node_mask[par] | (1u << idx);
                    node_logp[idx] = pool_lp[bpi];
                    const bool on_c = (node_on_chain[par] != 0u) && (dep <= eff_hist) && (ptok == hist_toks[dep - 1u]);
                    node_on_chain[idx] = on_c ? 1u : 0u;
                    node_chain_lp[idx] = on_c ? ((pool_clp[bpi] > -1e30f) ? pool_clp[bpi] : pool_lp[bpi]) : -INFINITY;
                    shared_n = idx + 1u;
                    shared_u = idx;
                } else {
                    shared_u = 16u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane_id = p.u[10];
    if (tid < M_tree) {
        const uint n_valid = shared_n;
        if (tid < n_valid) {
            tok_in_buf[tid] = node_tok[tid];
            pos_buf[tid] = mg_tag_pos(lane_id, base_pos + node_depth[tid]);
            tree_msk[tid] = node_mask[tid];
            parents_buf[tid] = node_parent[tid];
        } else {
            tok_in_buf[tid] = anchor_tok;
            pos_buf[tid] = mg_tag_pos(lane_id, base_pos);
            tree_msk[tid] = 1u | (1u << tid);
            parents_buf[tid] = 0u;
        }
    }
}

kernel void mg_compact_kv_all(
    device const MGKvDesc *kv_descs [[buffer(0)]],
    device const uint     *path_buf [[buffer(1)]],
    constant MGParams     &p        [[buffer(11)]],
    uint gid                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    const uint n_layers = p.u[0];
    const uint base_pos = p.u[1];
    const uint depth = p.u[2];
    if (gid >= n_layers) return;

    const MGKvDesc kd = kv_descs[gid];
    const uint is_sl = kd.is_sliding;
    const uint is_q4 = kd.pad;
    for (uint d = 1u; d <= depth; ++d) {
        const uint src_node = path_buf[d];
        if (src_node == d) continue;
        const uint dst_slot = (is_sl != 0u) ? ((base_pos + d) & 4095u) : (base_pos + d);
        const uint src_slot = (is_sl != 0u) ? ((base_pos + src_node) & 4095u) : (base_pos + src_node);
        if (is_q4 != 0u) {
            if (tid < 40u) {
                reinterpret_cast<device uint *>(kd.kc)[uint64_t(dst_slot) * 40ull + uint64_t(tid)] =
                    reinterpret_cast<device const uint *>(kd.kc)[uint64_t(src_slot) * 40ull + uint64_t(tid)];
                reinterpret_cast<device uint *>(kd.vc)[uint64_t(dst_slot) * 40ull + uint64_t(tid)] =
                    reinterpret_cast<device const uint *>(kd.vc)[uint64_t(src_slot) * 40ull + uint64_t(tid)];
            }
        } else {
            kd.kc[uint64_t(dst_slot) * 256u + uint64_t(tid)] = kd.kc[uint64_t(src_slot) * 256u + uint64_t(tid)];
            kd.vc[uint64_t(dst_slot) * 256u + uint64_t(tid)] = kd.vc[uint64_t(src_slot) * 256u + uint64_t(tid)];
        }
    }
}

kernel void mg_compact_trace(
    device bfloat     *trace_buf [[buffer(0)]],
    device const uint *path_buf  [[buffer(1)]],
    constant MGParams &p         [[buffer(11)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const uint row_elems = p.u[0];
    const uint depth = p.u[1];
    const uint col = gid * 256u + tid;
    if (col >= row_elems) return;

    for (uint d = 1u; d <= depth; ++d) {
        const uint src_node = path_buf[d];
        if (src_node == d) continue;
        trace_buf[uint64_t(d) * uint64_t(row_elems) + uint64_t(col)] =
            trace_buf[uint64_t(src_node) * uint64_t(row_elems) + uint64_t(col)];
    }
}

kernel void mg_gather_trace_rows(
    device const bfloat *src_trace [[buffer(0)]],
    device bfloat       *dst_trace [[buffer(1)]],
    device const uint   *row_map   [[buffer(2)]],
    constant MGParams   &p         [[buffer(11)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    const uint row_elems4 = p.u[0] >> 2;
    const uint T = p.u[1];
    const uint col4 = gid.x * 256u + tid;
    const uint t = gid.y;
    if (t >= T || col4 >= row_elems4) return;
    const uint src_row = row_map[t];
    ((device bfloat4 *)dst_trace)[uint64_t(t) * uint64_t(row_elems4) + uint64_t(col4)] =
        ((device const bfloat4 *)src_trace)[uint64_t(src_row) * uint64_t(row_elems4) + uint64_t(col4)];
}

kernel void mg_attn_gqa16_split_m8(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *part_o   [[buffer(3)]],
    device float        *part_ml  [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    const uint is_q4 = p.u[7];
    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];

    const uint qh = gid.x * 8u + simd_id;
    const uint m_base = gid.y * 4u;
    const uint sp = gid.z;
    if (qh >= 32u || m_base >= M || sp >= num_splits) return;

    const uint m_cnt = min(4u, M - m_base);
    const uint kvh = qh >> 4;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q4[4];
    float4 ac[4];
    float mi_v[4];
    float li_v[4];
    uint cur_pos[4];
    uint start_p[4];
    uint msk[4];
    uint min_start = 0xFFFFFFFFu;
    uint max_start = 0u;
    uint min_pos = 0xFFFFFFFFu;
    uint max_pos = 0u;
    uint any_mask = 0u;

    #pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint gm = min(m_base + mi, M - 1u);
        const uint64_t q_off4 = (uint64_t(gm) * 4096u + uint64_t(qh) * 128u) >> 2;
        q4[mi] = ((device const float4 *)Q)[q_off4 + simd_lane];
        ac[mi] = float4(0.0f);
        mi_v[mi] = -INFINITY;
        li_v[mi] = 0.0f;
        const uint cp = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm);
        const uint st = (is_sliding != 0u && cp >= 2047u) ? (cp - 2047u) : 0u;
        cur_pos[mi] = cp;
        start_p[mi] = st;
        msk[mi] = (use_tree_mask != 0u && mi < m_cnt) ? tree_msk[gm] : 0u;
        if (mi < m_cnt) {
            min_start = min(min_start, st);
            max_start = max(max_start, st);
            min_pos = min(min_pos, cp);
            max_pos = max(max_pos, cp);
            any_mask |= msk[mi];
        }
    }

    const uint ld_s0 = tid >> 5;
    const uint ld_l  = tid & 31u;
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            if (ld_s0 < blk_len) {
                const uint kp = min_start + step_blk + ld_s0;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s0][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l)) : K4[off4 + ld_l];
                sV[ld_s0][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l)) : V4[off4 + ld_l];
            }
            const uint ld_s1 = ld_s0 + 8u;
            if (ld_s1 < blk_len) {
                const uint kp = min_start + step_blk + ld_s1;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s1][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l)) : K4[off4 + ld_l];
                sV[ld_s1][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l)) : V4[off4 + ld_l];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 4u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc[4][8];
                    float mx[4] = {mi_v[0], mi_v[1], mi_v[2], mi_v[3]};
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 k4 = float4(sK[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float s = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            sc[mi][b] = s;
                            mx[mi] = max(mx[mi], s);
                        }
                    }
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        const float a = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - mx[mi]);
                        ac[mi] *= a; li_v[mi] *= a; mi_v[mi] = mx[mi];
                    }
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 v4 = float4(sV[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float bt = exp2(sc[mi][b] - mx[mi]);
                            ac[mi] = fma(v4, bt, ac[mi]);
                            li_v[mi] += bt;
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    const float4 k4 = float4(sK[b][simd_lane]);
                    const float4 v4 = float4(sV[b][simd_lane]);
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        if (mi < m_cnt && kp >= start_p[mi] && kp <= cur_pos[mi]) {
                            const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            const float m_new = max(mi_v[mi], score);
                            const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                            const float beta = exp2(score - m_new);
                            ac[mi] = fma(v4, beta, ac[mi] * alpha);
                            li_v[mi] = fma(li_v[mi], alpha, beta);
                            mi_v[mi] = m_new;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint pref_keys = (min_start < base_pos) ? (base_pos - min_start) : 0u;
        const uint total_keys = pref_keys + M;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        const uint p_end = min(k_end, pref_keys);
        for (uint step_blk = k_beg; step_blk < p_end; step_blk += 16u) {
            const uint blk_len = min(16u, p_end - step_blk);
            if (ld_s0 < blk_len) {
                const uint kp = min_start + step_blk + ld_s0;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s0][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l)) : K4[off4 + ld_l];
                sV[ld_s0][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l)) : V4[off4 + ld_l];
            }
            const uint ld_s1 = ld_s0 + 8u;
            if (ld_s1 < blk_len) {
                const uint kp = min_start + step_blk + ld_s1;
                const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                sK[ld_s1][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l)) : K4[off4 + ld_l];
                sV[ld_s1][ld_l] = (is_q4 != 0u) ? bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l)) : V4[off4 + ld_l];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 4u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc[4][8];
                    float mx[4] = {mi_v[0], mi_v[1], mi_v[2], mi_v[3]};
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 k4 = float4(sK[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float s = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            sc[mi][b] = s;
                            mx[mi] = max(mx[mi], s);
                        }
                    }
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        const float a = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - mx[mi]);
                        ac[mi] *= a; li_v[mi] *= a; mi_v[mi] = mx[mi];
                    }
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float4 v4 = float4(sV[sub + b][simd_lane]);
                        #pragma unroll
                        for (uint mi = 0u; mi < 4u; ++mi) {
                            const float bt = exp2(sc[mi][b] - mx[mi]);
                            ac[mi] = fma(v4, bt, ac[mi]);
                            li_v[mi] += bt;
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    const float4 k4 = float4(sK[b][simd_lane]);
                    const float4 v4 = float4(sV[b][simd_lane]);
                    #pragma unroll
                    for (uint mi = 0u; mi < 4u; ++mi) {
                        if (mi < m_cnt && kp >= start_p[mi]) {
                            const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                            const float m_new = max(mi_v[mi], score);
                            const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                            const float beta = exp2(score - m_new);
                            ac[mi] = fma(v4, beta, ac[mi] * alpha);
                            li_v[mi] = fma(li_v[mi], alpha, beta);
                            mi_v[mi] = m_new;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint t_beg = max(k_beg, pref_keys);
        for (uint step = t_beg; step < k_end; ++step) {
            const uint j = step - pref_keys;
            if (((any_mask >> j) & 1u) == 0u) continue;
            const uint slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t kv_off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 k4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, simd_lane) : float4(K4[kv_off4 + simd_lane]);
            const float4 v4 = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, simd_lane) : float4(V4[kv_off4 + simd_lane]);
            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                if (mi < m_cnt && ((msk[mi] >> j) & 1u) != 0u) {
                    const float score = simd_sum(dot(q4[mi], k4)) * scale_log2;
                    const float m_new = max(mi_v[mi], score);
                    const float alpha = (mi_v[mi] == -INFINITY) ? 0.0f : exp2(mi_v[mi] - m_new);
                    const float beta = exp2(score - m_new);
                    ac[mi] = fma(v4, beta, ac[mi] * alpha);
                    li_v[mi] = fma(li_v[mi], alpha, beta);
                    mi_v[mi] = m_new;
                }
            }
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
        if (mi >= m_cnt) break;
        const uint64_t idx = (uint64_t(m_base + mi) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
        ((device float4 *)part_o)[idx * 32u + simd_lane] = ac[mi];
        if (simd_lane == 0u) {
            part_ml[idx * 2u] = mi_v[mi];
            part_ml[idx * 2u + 1u] = li_v[mi];
        }
    }
}

kernel void cand_attn_m1_32tg_nosal(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const float  *Gate     [[buffer(3)]],
    device bfloat       *Out_bf16 [[buffer(4)]],
    constant MGParams   &p        [[buffer(11)]],
    uint qh                       [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]])
{
    if (qh >= 32u) return;
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint is_q4 = p.u[8];
    const uint kvh = qh >> 4;
    const uint start_p = (is_sliding != 0u && base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
    const uint total_keys = base_pos - start_p + 1u;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    device const float4 *Q4 = reinterpret_cast<device const float4 *>(Q) + uint64_t(qh) * 32ull;
    const float4 qv = Q4[lane] * scale_log2;
    device const bfloat4 *K4 = reinterpret_cast<device const bfloat4 *>(K_cache);
    device const bfloat4 *V4 = reinterpret_cast<device const bfloat4 *>(V_cache);
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);

    float4 ac = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;
    if (is_q4 == 0u) {
        for (uint k = sg; k < total_keys; k += 4u) {
            const uint kp = start_p + k;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float s = simd_sum(dot(qv, float4(K4[off4 + lane])));
            const float mn = max(m_i, s);
            const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mn);
            const float bt = exp2(s - mn);
            ac = fma(float4(V4[off4 + lane]), bt, ac * a);
            l_i = fma(l_i, a, bt);
            m_i = mn;
        }
    } else {
        for (uint k = sg; k < total_keys; k += 4u) {
            const uint kp = start_p + k;
            const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const float s = simd_sum(dot(qv, mg_kv_deq4_f4(Kb, slot, kvh, lane)));
            const float mn = max(m_i, s);
            const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mn);
            const float bt = exp2(s - mn);
            ac = fma(mg_kv_deq4_f4(Vb, slot, kvh, lane), bt, ac * a);
            l_i = fma(l_i, a, bt);
            m_i = mn;
        }
    }

    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup float4 so[4][32];
    if (lane == 0u) { sm[sg] = m_i; sl[sg] = l_i; }
    so[sg][lane] = ac;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mx = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sl[s] > 0.0f) mx = max(mx, sm[s]);
        }
        float4 tot = float4(0.0f);
        float ls = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sl[s] > 0.0f) {
                const float w = exp2(sm[s] - mx);
                tot = fma(so[s][lane], w, tot);
                ls = fma(sl[s], w, ls);
            }
        }
        const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        device const float4 *G4 = reinterpret_cast<device const float4 *>(Gate) + uint64_t(qh) * 32ull;
        device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(Out_bf16) + uint64_t(qh) * 32ull;
        O4[lane] = bfloat4((tot * inv) / (1.0f + exp2(-G4[lane] * 1.4426950408889634f)));
    }
}

kernel void cand_attn_dec_nosal(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const uint   *pos_buf  [[buffer(3)]],
    device const uint   *tree_msk [[buffer(4)]],
    device const float  *Gate     [[buffer(5)]],
    device float        *x_sum    [[buffer(6)]],
    device bfloat       *x_t16    [[buffer(7)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    const uint t16_tot = p.u[7];
    const uint t16_row_base = p.u[8];
    const uint row_major_out = p.u[9];
    const uint is_q4 = p.u[10];

    const uint grp = gid.x;
    const uint m = gid.y;
    if (grp >= 16u || m >= M) return;
    const uint kvh = grp >> 3;
    const uint qh0 = grp * 2u;
    const uint qh1 = qh0 + 1u;

    const uint my_pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[m]) : (base_pos + m);
    const uint start_p = (is_sliding != 0u && my_pos >= 2047u) ? (my_pos - 2047u) : 0u;
    const uint my_msk = (use_tree_mask != 0u) ? tree_msk[m] : 0u;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    device const float4 *Q4 = reinterpret_cast<device const float4 *>(Q) + uint64_t(m) * 1024ull;
    const float4 q0 = Q4[qh0 * 32u + lane] * scale_log2;
    const float4 q1 = Q4[qh1 * 32u + lane] * scale_log2;

    device const bfloat4 *K4 = reinterpret_cast<device const bfloat4 *>(K_cache);
    device const bfloat4 *V4 = reinterpret_cast<device const bfloat4 *>(V_cache);
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);

    float4 ac0 = float4(0.0f), ac1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint pref_end = (use_tree_mask != 0u) ? base_pos : (my_pos + 1u);
    const uint pref_keys = (pref_end > start_p) ? (pref_end - start_p) : 0u;
    if (is_q4 == 0u) {
        for (uint k = sg; k < pref_keys; k += 4u) {
            const uint kp = start_p + k;
            const uint sl = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const uint64_t off4 = (uint64_t(sl) * 256u + uint64_t(kvh) * 128u) >> 2;
            const float4 kv = float4(K4[off4 + lane]);
            const float4 vv = float4(V4[off4 + lane]);
            const float s0 = simd_sum(dot(q0, kv));
            const float s1 = simd_sum(dot(q1, kv));
            const float mn0 = max(m0, s0);
            const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn0);
            const float bt0 = exp2(s0 - mn0);
            ac0 = fma(vv, bt0, ac0 * a0);
            l0 = fma(l0, a0, bt0);
            m0 = mn0;
            const float mn1 = max(m1, s1);
            const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn1);
            const float bt1 = exp2(s1 - mn1);
            ac1 = fma(vv, bt1, ac1 * a1);
            l1 = fma(l1, a1, bt1);
            m1 = mn1;
        }
        if (use_tree_mask != 0u) {
            for (uint b = sg; b < M; b += 4u) {
                if (((my_msk >> b) & 1u) == 0u) continue;
                const uint kp = base_pos + b;
                const uint sl = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(sl) * 256u + uint64_t(kvh) * 128u) >> 2;
                const float4 kv = float4(K4[off4 + lane]);
                const float4 vv = float4(V4[off4 + lane]);
                const float s0 = simd_sum(dot(q0, kv));
                const float s1 = simd_sum(dot(q1, kv));
                const float mn0 = max(m0, s0);
                const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn0);
                const float bt0 = exp2(s0 - mn0);
                ac0 = fma(vv, bt0, ac0 * a0);
                l0 = fma(l0, a0, bt0);
                m0 = mn0;
                const float mn1 = max(m1, s1);
                const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn1);
                const float bt1 = exp2(s1 - mn1);
                ac1 = fma(vv, bt1, ac1 * a1);
                l1 = fma(l1, a1, bt1);
                m1 = mn1;
            }
        }
    } else {
        for (uint k = sg; k < pref_keys; k += 4u) {
            const uint kp = start_p + k;
            const uint sl = (is_sliding != 0u) ? (kp & 4095u) : kp;
            const float4 kv = mg_kv_deq4_f4(Kb, sl, kvh, lane);
            const float4 vv = mg_kv_deq4_f4(Vb, sl, kvh, lane);
            const float s0 = simd_sum(dot(q0, kv));
            const float s1 = simd_sum(dot(q1, kv));
            const float mn0 = max(m0, s0);
            const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn0);
            const float bt0 = exp2(s0 - mn0);
            ac0 = fma(vv, bt0, ac0 * a0);
            l0 = fma(l0, a0, bt0);
            m0 = mn0;
            const float mn1 = max(m1, s1);
            const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn1);
            const float bt1 = exp2(s1 - mn1);
            ac1 = fma(vv, bt1, ac1 * a1);
            l1 = fma(l1, a1, bt1);
            m1 = mn1;
        }
        if (use_tree_mask != 0u) {
            for (uint b = sg; b < M; b += 4u) {
                if (((my_msk >> b) & 1u) == 0u) continue;
                const uint kp = base_pos + b;
                const uint sl = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const float4 kv = mg_kv_deq4_f4(Kb, sl, kvh, lane);
                const float4 vv = mg_kv_deq4_f4(Vb, sl, kvh, lane);
                const float s0 = simd_sum(dot(q0, kv));
                const float s1 = simd_sum(dot(q1, kv));
                const float mn0 = max(m0, s0);
                const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn0);
                const float bt0 = exp2(s0 - mn0);
                ac0 = fma(vv, bt0, ac0 * a0);
                l0 = fma(l0, a0, bt0);
                m0 = mn0;
                const float mn1 = max(m1, s1);
                const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn1);
                const float bt1 = exp2(s1 - mn1);
                ac1 = fma(vv, bt1, ac1 * a1);
                l1 = fma(l1, a1, bt1);
                m1 = mn1;
            }
        }
    }

    threadgroup float sm0[4], sl0[4], sm1[4], sl1[4];
    threadgroup float4 so0[4][32], so1[4][32];
    if (lane == 0u) {
        sm0[sg] = m0; sl0[sg] = l0;
        sm1[sg] = m1; sl1[sg] = l1;
    }
    so0[sg][lane] = ac0;
    so1[sg][lane] = ac1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sl0[s] > 0.0f) mx0 = max(mx0, sm0[s]);
            if (sl1[s] > 0.0f) mx1 = max(mx1, sm1[s]);
        }
        float4 tot0 = float4(0.0f), tot1 = float4(0.0f);
        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sl0[s] > 0.0f) {
                const float w = exp2(sm0[s] - mx0);
                tot0 = fma(so0[s][lane], w, tot0);
                ls0 = fma(sl0[s], w, ls0);
            }
            if (sl1[s] > 0.0f) {
                const float w = exp2(sm1[s] - mx1);
                tot1 = fma(so1[s][lane], w, tot1);
                ls1 = fma(sl1[s], w, ls1);
            }
        }
        const float inv0 = (ls0 > 0.0f) ? (1.0f / ls0) : 0.0f;
        const float inv1 = (ls1 > 0.0f) ? (1.0f / ls1) : 0.0f;
        const float l2e = 1.4426950408889634f;
        device const float4 *G4 = reinterpret_cast<device const float4 *>(Gate) + uint64_t(m) * 1024ull;
        const bfloat4 ob0 = bfloat4((tot0 * inv0) / (1.0f + exp2(-G4[qh0 * 32u + lane] * l2e)));
        const bfloat4 ob1 = bfloat4((tot1 * inv1) / (1.0f + exp2(-G4[qh1 * 32u + lane] * l2e)));

        const uint dst_row = t16_row_base + m;
        const uint padM = (t16_tot <= 8u) ? 8u : 16u;
        const bool do_zero = (t16_row_base == 0u && m == 0u && t16_tot >= 2u && t16_tot < padM);
        if (row_major_out != 0u) {
            device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(x_t16) + uint64_t(dst_row) * 1024ull;
            O4[qh0 * 32u + lane] = ob0;
            O4[qh1 * 32u + lane] = ob1;
        } else if (t16_tot >= 2u && t16_tot <= 16u) {
            const uint c0 = qh0 * 128u + lane * 4u;
            const uint c1 = qh1 * 128u + lane * 4u;
            t16_k64_store_bf4_m16(x_t16, dst_row, c0, 4096u, ob0);
            t16_k64_store_bf4_m16(x_t16, dst_row, c1, 4096u, ob1);
            if (do_zero) {
                for (uint zr = t16_tot; zr < padM; ++zr) {
                    t16_k64_store_bf4_m16(x_t16, zr, c0, 4096u, bfloat4(0.0bf));
                    t16_k64_store_bf4_m16(x_t16, zr, c1, 4096u, bfloat4(0.0bf));
                }
            }
        }
        const float ps = ((float(ob0.x) + float(ob0.y)) + (float(ob0.z) + float(ob0.w)))
                       + ((float(ob1.x) + float(ob1.y)) + (float(ob1.z) + float(ob1.w)));
        const float gs = simd_sum(ps);
        if (lane == 0u) {
            x_sum[uint64_t(m) * 16ull + uint64_t(grp)] = gs;
            if (do_zero) {
                for (uint zr = t16_tot; zr < padM; ++zr) {
                    x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
                }
            }
        }
    }
}

kernel void mg_reduce_xsum16_to_256(
    device const float *xsum16  [[buffer(0)]],
    device float       *xsum256 [[buffer(1)]],
    constant MGParams  &p       [[buffer(11)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint G = p.u[1];
    const uint padM = (M <= 8u) ? 8u : 16u;
    const uint g = gid.x * 8u + (tid >> 4);
    const uint row = gid.y;
    if (g >= G || row >= M) return;
    const uint l16 = tid & 15u;
    const float v = xsum16[uint64_t(row) * uint64_t(G * 16u) + uint64_t(g * 16u + l16)];
    const float s = simd16_sum(v);
    if (l16 == 0u) {
        xsum256[uint64_t(row) * uint64_t(G) + uint64_t(g)] = s;
        if (row == 0u && M < padM) {
            for (uint zr = M; zr < padM; ++zr) {
                xsum256[uint64_t(zr) * uint64_t(G) + uint64_t(g)] = 0.0f;
            }
        }
    }
}

kernel void cand_attn_m1_16q_4sg_sal(
    device const float            *Q        [[buffer(0)]],
    device const bfloat           *K_cache  [[buffer(1)]],
    device const bfloat           *V_cache  [[buffer(2)]],
    device const float            *Gate     [[buffer(3)]],
    device bfloat                 *Out_bf16 [[buffer(4)]],
    device float                  *x_sum    [[buffer(5)]],
    device coherent(device) float *PartO    [[buffer(6)]],
    device coherent(device) float *PartML   [[buffer(7)]],
    device atomic_uint            *locks    [[buffer(8)]],
    device bfloat                 *x_t16    [[buffer(9)]],
    constant MGParams             &p        [[buffer(11)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint is_q4 = p.u[8];
    const uint kvh = gid.x;
    const uint sp = gid.z;
    if (kvh >= 2u || sp >= num_splits) return;

    const uint q_loc = tid >> 3;
    const uint d_grp = tid & 7u;
    const uint qh = kvh * 16u + q_loc;

    const uint start_p = (is_sliding != 0u && base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
    const uint total_keys = base_pos - start_p + 1u;
    const uint chunk = (total_keys + num_splits - 1u) / num_splits;
    const uint k_beg = min(sp * chunk, total_keys);
    const uint k_end = min(k_beg + chunk, total_keys);

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    device const float4 *Q4 = (device const float4 *)Q + (uint64_t(qh) * 32ull) + uint64_t(d_grp * 4u);
    float4 qv[4];
    float4 ac[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { qv[i] = Q4[i] * scale_log2; ac[i] = float4(0.0f); }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);

    const uint ld_k0 = tid >> 5;
    const uint ld_l  = tid & 31u;

    for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
        const uint blk_len = min(16u, k_end - step_blk);
        if (is_q4 == 0u) {
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = start_p + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = start_p + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    sK[b][ld_l] = bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l));
                    sV[b][ld_l] = bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[16];
        float mx = m_i;
        for (uint b = 0u; b < blk_len; ++b) {
            float dotp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dotp += dot(qv[i], float4(sK[b][d_grp * 4u + uint(i)]));
            const float s = simd8_sum(dotp);
            sc[b] = s;
            mx = max(mx, s);
        }
        const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ac[i] *= a;
        l_i *= a;
        m_i = mx;
        for (uint b = 0u; b < blk_len; ++b) {
            const float bt = exp2(sc[b] - mx);
            l_i += bt;
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint64_t sp_base = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 512ull;
    device coherent(device) float4 *Po4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sp_base + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) Po4[i] = ac[i];
    if (d_grp == 0u) {
        const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 16ull + uint64_t(q_loc);
        PartML[ml_idx * 2ull] = m_i;
        PartML[ml_idx * 2ull + 1ull] = l_i;
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint tg_is_last[1];
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[kvh], 1u, memory_order_relaxed);
        if (prev == num_splits - 1u) {
            atomic_store_explicit(&locks[kvh], 0u, memory_order_relaxed);
            tg_is_last[0] = 1u;
        } else {
            tg_is_last[0] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last[0] == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    float m_max = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) {
        const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc);
        const float mv = PartML[ml_idx * 2ull];
        const float lv = PartML[ml_idx * 2ull + 1ull];
        if (lv > 0.0f) m_max = max(m_max, mv);
    }

    float4 os[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float l_sum = 0.0f;
    {
        #pragma clang fp reassociate(off)
        for (uint s = 0u; s < num_splits; ++s) {
            const uint64_t ml_idx = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc);
            const float mv = PartML[ml_idx * 2ull];
            const float lv = PartML[ml_idx * 2ull + 1ull];
            if (lv > 0.0f) {
                const float w = exp2(mv - m_max);
                const uint64_t sb = (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 512ull + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
                device coherent(device) float4 *Ps4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sb;
                #pragma unroll
                for (int i = 0; i < 4; ++i) os[i] = os[i] + Ps4[i] * w;
                l_sum = l_sum + lv * w;
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float l2e = 1.4426950408889634f;
    const uint t16_tot = p.u[5];
    const uint t16_row = p.u[6];
    const uint skip_ob = p.u[7];
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    device const float4 *G4 = (device const float4 *)Gate + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    device bfloat4 *O4 = (device bfloat4 *)Out_bf16 + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bfloat4 ob = bfloat4((os[i] * inv_l) / (1.0f + exp2(-G4[i] * l2e)));
        if (skip_ob == 0u) O4[i] = ob;
        if (t16_tot >= 2u && t16_tot <= 16u) {
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            t16_k64_store_bf4_m16(x_t16, t16_row, col, 4096u, ob);
            if (t16_row == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
            }
        }
        part_s += (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    }
    const float g256 = simd16_sum(part_s);
    if ((tid & 15u) == 0u) {
        const uint grp = kvh * 8u + (tid >> 4);
        x_sum[grp] = g256;
        if (t16_tot >= 2u && t16_tot <= 16u && t16_row == 0u && t16_tot < padM) {
            for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16u + uint64_t(grp)] = 0.0f;
        }
    }
}

kernel void cand_attn_m8_16q_4sg_2p(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device float        *PartO    [[buffer(3)]],
    device float        *PartML   [[buffer(4)]],
    device const uint   *pos_buf  [[buffer(5)]],
    device const uint   *tree_msk [[buffer(6)]],
    constant MGParams   &p        [[buffer(11)]],
    uint3 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    const uint is_q4 = p.u[7];

    const uint kvh = gid.x;
    const uint m_base = gid.y * 2u;
    const uint sp = gid.z;
    if (kvh >= 2u || m_base >= M || sp >= num_splits) return;
    const uint m_cnt = min(2u, M - m_base);

    const uint q_loc = tid >> 3;
    const uint d_grp = tid & 7u;
    const uint qh = kvh * 16u + q_loc;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q0[4], q1[4], ac0[4], ac1[4];
    const uint gm0 = m_base;
    const uint gm1 = min(m_base + 1u, M - 1u);
    device const float4 *Q0p = (device const float4 *)Q + (uint64_t(gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    device const float4 *Q1p = (device const float4 *)Q + (uint64_t(gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = Q0p[i] * scale_log2;
        q1[i] = Q1p[i] * scale_log2;
        ac0[i] = float4(0.0f);
        ac1[i] = float4(0.0f);
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint cp0 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm0]) : (base_pos + gm0);
    const uint cp1 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm1]) : (base_pos + gm1);
    const uint st0 = (is_sliding != 0u && cp0 >= 2047u) ? (cp0 - 2047u) : 0u;
    const uint st1 = (is_sliding != 0u && cp1 >= 2047u) ? (cp1 - 2047u) : 0u;
    const uint msk0 = (use_tree_mask != 0u) ? tree_msk[gm0] : 0u;
    const uint msk1 = (use_tree_mask != 0u && m_cnt == 2u) ? tree_msk[gm1] : 0u;

    const uint min_start = (m_cnt == 2u) ? min(st0, st1) : st0;
    const uint max_start = (m_cnt == 2u) ? max(st0, st1) : st0;
    const uint min_pos   = (m_cnt == 2u) ? min(cp0, cp1) : cp0;
    const uint max_pos   = (m_cnt == 2u) ? max(cp0, cp1) : cp0;
    const uint any_mask  = msk0 | msk1;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);
    const uint ld_k0 = tid >> 5;
    const uint ld_l  = tid & 31u;

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            if (is_q4 == 0u) {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                        sK[b][ld_l] = K4[off4 + ld_l];
                        sV[b][ld_l] = V4[off4 + ld_l];
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        sK[b][ld_l] = bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l));
                        sV[b][ld_l] = bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0 && kp <= cp0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1 && kp <= cp1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint pref_keys = (min_start < base_pos) ? (base_pos - min_start) : 0u;
        const uint total_keys = pref_keys + M;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        const uint p_end = min(k_end, pref_keys);

        for (uint step_blk = k_beg; step_blk < p_end; step_blk += 16u) {
            const uint blk_len = min(16u, p_end - step_blk);
            if (is_q4 == 0u) {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                        sK[b][ld_l] = K4[off4 + ld_l];
                        sV[b][ld_l] = V4[off4 + ld_l];
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        sK[b][ld_l] = bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l));
                        sV[b][ld_l] = bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint t_beg = max(k_beg, pref_keys);
        for (uint step = t_beg; step < k_end; ++step) {
            const uint j = step - pref_keys;
            if (((any_mask >> j) & 1u) == 0u) continue;
            const uint slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            if (((msk0 >> j) & 1u) != 0u) {
                float d0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 kv = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, c4) : float4(K4[off4 + c4]);
                    d0 += dot(q0[i], kv);
                }
                const float sc = simd8_sum(d0);
                const float mn = max(m0, sc);
                const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 vv = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, c4) : float4(V4[off4 + c4]);
                    ac0[i] = fma(vv, bt, ac0[i] * a);
                }
                l0 = fma(l0, a, bt); m0 = mn;
            }
            if (m_cnt == 2u && ((msk1 >> j) & 1u) != 0u) {
                float d1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 kv = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, c4) : float4(K4[off4 + c4]);
                    d1 += dot(q1[i], kv);
                }
                const float sc = simd8_sum(d1);
                const float mn = max(m1, sc);
                const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 vv = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, c4) : float4(V4[off4 + c4]);
                    ac1[i] = fma(vv, bt, ac1[i] * a);
                }
                l1 = fma(l1, a, bt); m1 = mn;
            }
        }
    }

    device float4 *Po4 = (device float4 *)PartO;
    const uint64_t idx0 = (uint64_t(gm0) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
    #pragma unroll
    for (int i = 0; i < 4; ++i) Po4[idx0 * 32ull + uint64_t(d_grp * 4u + uint(i))] = ac0[i];
    if (d_grp == 0u) { PartML[idx0 * 2ull] = m0; PartML[idx0 * 2ull + 1ull] = l0; }
    if (m_cnt == 2u) {
        const uint64_t idx1 = (uint64_t(gm1) * 32u + uint64_t(qh)) * uint64_t(num_splits) + uint64_t(sp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) Po4[idx1 * 32ull + uint64_t(d_grp * 4u + uint(i))] = ac1[i];
        if (d_grp == 0u) { PartML[idx1 * 2ull] = m1; PartML[idx1 * 2ull + 1ull] = l1; }
    }
}

kernel void cand_attn_m8_16q_4sg_sal(
    device const float            *Q        [[buffer(0)]],
    device const bfloat           *K_cache  [[buffer(1)]],
    device const bfloat           *V_cache  [[buffer(2)]],
    device coherent(device) float *PartO    [[buffer(3)]],
    device coherent(device) float *PartML   [[buffer(4)]],
    device const uint             *pos_buf  [[buffer(5)]],
    device const uint             *tree_msk [[buffer(6)]],
    device const float            *Gate     [[buffer(7)]],
    device atomic_uint            *locks    [[buffer(8)]],
    device float                  *x_sum    [[buffer(9)]],
    device bfloat                 *x_t16    [[buffer(10)]],
    constant MGParams             &p        [[buffer(11)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint num_splits = p.u[4];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    const uint t16_tot = p.u[7];
    const uint t16_row_base = p.u[8];
    const uint is_q4 = p.u[10];

    const uint kvh = gid.x;
    const uint m_base = gid.y * 2u;
    const uint sp = gid.z;
    if (kvh >= 2u || m_base >= M || sp >= num_splits) return;
    const uint m_cnt = min(2u, M - m_base);

    const uint q_loc = tid >> 3;
    const uint d_grp = tid & 7u;
    const uint qh = kvh * 16u + q_loc;
    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    float4 q0[4], q1[4], ac0[4], ac1[4];
    const uint gm0 = m_base;
    const uint gm1 = min(m_base + 1u, M - 1u);
    device const float4 *Q0p = (device const float4 *)Q + (uint64_t(gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    device const float4 *Q1p = (device const float4 *)Q + (uint64_t(gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = Q0p[i] * scale_log2;
        q1[i] = Q1p[i] * scale_log2;
        ac0[i] = float4(0.0f);
        ac1[i] = float4(0.0f);
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint cp0 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm0]) : (base_pos + gm0);
    const uint cp1 = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm1]) : (base_pos + gm1);
    const uint st0 = (is_sliding != 0u && cp0 >= 2047u) ? (cp0 - 2047u) : 0u;
    const uint st1 = (is_sliding != 0u && cp1 >= 2047u) ? (cp1 - 2047u) : 0u;
    const uint msk0 = (use_tree_mask != 0u) ? tree_msk[gm0] : 0u;
    const uint msk1 = (use_tree_mask != 0u && m_cnt == 2u) ? tree_msk[gm1] : 0u;

    const uint min_start = (m_cnt == 2u) ? min(st0, st1) : st0;
    const uint max_start = (m_cnt == 2u) ? max(st0, st1) : st0;
    const uint min_pos   = (m_cnt == 2u) ? min(cp0, cp1) : cp0;
    const uint max_pos   = (m_cnt == 2u) ? max(cp0, cp1) : cp0;
    const uint any_mask  = msk0 | msk1;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);
    const uint ld_k0 = tid >> 5;
    const uint ld_l  = tid & 31u;

    if (use_tree_mask == 0u) {
        const uint total_keys = max_pos - min_start + 1u;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);

        for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
            const uint blk_len = min(16u, k_end - step_blk);
            if (is_q4 == 0u) {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                        sK[b][ld_l] = K4[off4 + ld_l];
                        sV[b][ld_l] = V4[off4 + ld_l];
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        sK[b][ld_l] = bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l));
                        sV[b][ld_l] = bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start) && (kp0 + 15u <= min_pos);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0 && kp <= cp0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1 && kp <= cp1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint pref_keys = (min_start < base_pos) ? (base_pos - min_start) : 0u;
        const uint total_keys = pref_keys + M;
        const uint chunk = (total_keys + num_splits - 1u) / num_splits;
        const uint k_beg = min(sp * chunk, total_keys);
        const uint k_end = min(k_beg + chunk, total_keys);
        const uint p_end = min(k_end, pref_keys);

        for (uint step_blk = k_beg; step_blk < p_end; step_blk += 16u) {
            const uint blk_len = min(16u, p_end - step_blk);
            if (is_q4 == 0u) {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                        sK[b][ld_l] = K4[off4 + ld_l];
                        sV[b][ld_l] = V4[off4 + ld_l];
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) {
                    const uint b = u + ld_k0;
                    if (b < blk_len) {
                        const uint kp = min_start + step_blk + b;
                        const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                        sK[b][ld_l] = bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l));
                        sV[b][ld_l] = bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kp0 = min_start + step_blk;
            const bool full_blk = (blk_len == 16u) && (m_cnt == 2u) && (kp0 >= max_start);
            if (full_blk) {
                for (uint sub = 0u; sub < 16u; sub += 8u) {
                    float sc0[8], sc1[8];
                    float mx0 = m0, mx1 = m1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        float d0 = 0.0f, d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 kv = float4(sK[sub + b][d_grp * 4u + uint(i)]);
                            d0 += dot(q0[i], kv);
                            d1 += dot(q1[i], kv);
                        }
                        const float s0 = simd8_sum(d0); sc0[b] = s0; mx0 = max(mx0, s0);
                        const float s1 = simd8_sum(d1); sc1[b] = s1; mx1 = max(mx1, s1);
                    }
                    const float a0 = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mx0);
                    const float a1 = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mx1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { ac0[i] *= a0; ac1[i] *= a1; }
                    l0 *= a0; m0 = mx0; l1 *= a1; m1 = mx1;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        const float b0 = exp2(sc0[b] - mx0); l0 += b0;
                        const float b1 = exp2(sc1[b] - mx1); l1 += b1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 vv = float4(sV[sub + b][d_grp * 4u + uint(i)]);
                            ac0[i] = fma(vv, b0, ac0[i]);
                            ac1[i] = fma(vv, b1, ac1[i]);
                        }
                    }
                }
            } else {
                for (uint b = 0u; b < blk_len; ++b) {
                    const uint kp = kp0 + b;
                    if (kp >= st0) {
                        float d0 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d0 += dot(q0[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d0);
                        const float mn = max(m0, sc);
                        const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac0[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac0[i] * a);
                        l0 = fma(l0, a, bt); m0 = mn;
                    }
                    if (m_cnt == 2u && kp >= st1) {
                        float d1 = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) d1 += dot(q1[i], float4(sK[b][d_grp * 4u + uint(i)]));
                        const float sc = simd8_sum(d1);
                        const float mn = max(m1, sc);
                        const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                        const float bt = exp2(sc - mn);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) ac1[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac1[i] * a);
                        l1 = fma(l1, a, bt); m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint t_beg = max(k_beg, pref_keys);
        for (uint step = t_beg; step < k_end; ++step) {
            const uint j = step - pref_keys;
            if (((any_mask >> j) & 1u) == 0u) continue;
            const uint slot = (is_sliding != 0u) ? ((base_pos + j) & 4095u) : (base_pos + j);
            const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
            if (((msk0 >> j) & 1u) != 0u) {
                float d0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 kv = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, c4) : float4(K4[off4 + c4]);
                    d0 += dot(q0[i], kv);
                }
                const float sc = simd8_sum(d0);
                const float mn = max(m0, sc);
                const float a = (m0 == -INFINITY) ? 0.0f : exp2(m0 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 vv = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, c4) : float4(V4[off4 + c4]);
                    ac0[i] = fma(vv, bt, ac0[i] * a);
                }
                l0 = fma(l0, a, bt); m0 = mn;
            }
            if (m_cnt == 2u && ((msk1 >> j) & 1u) != 0u) {
                float d1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 kv = (is_q4 != 0u) ? mg_kv_deq4_f4(Kb, slot, kvh, c4) : float4(K4[off4 + c4]);
                    d1 += dot(q1[i], kv);
                }
                const float sc = simd8_sum(d1);
                const float mn = max(m1, sc);
                const float a = (m1 == -INFINITY) ? 0.0f : exp2(m1 - mn);
                const float bt = exp2(sc - mn);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint c4 = d_grp * 4u + uint(i);
                    const float4 vv = (is_q4 != 0u) ? mg_kv_deq4_f4(Vb, slot, kvh, c4) : float4(V4[off4 + c4]);
                    ac1[i] = fma(vv, bt, ac1[i] * a);
                }
                l1 = fma(l1, a, bt); m1 = mn;
            }
        }
    }

    if (num_splits > 1u) {
        device coherent(device) uint4 *Po16 = reinterpret_cast<device coherent(device) uint4 *>(PartO);
        const uint idx0 = (gm0 * 32u + qh) * num_splits + sp;
        if (l0 > 0.0f) {
            const float il0 = 1.0f / l0;
            Po16[idx0 * 16u + d_grp * 2u]      = uint4(as_type<uint2>(bfloat4(ac0[0] * il0)), as_type<uint2>(bfloat4(ac0[1] * il0)));
            Po16[idx0 * 16u + d_grp * 2u + 1u] = uint4(as_type<uint2>(bfloat4(ac0[2] * il0)), as_type<uint2>(bfloat4(ac0[3] * il0)));
        } else {
            Po16[idx0 * 16u + d_grp * 2u]      = uint4(0u);
            Po16[idx0 * 16u + d_grp * 2u + 1u] = uint4(0u);
        }
        if (d_grp == 0u) { PartML[idx0 * 2u] = m0; PartML[idx0 * 2u + 1u] = l0; }
        if (m_cnt == 2u) {
            const uint idx1 = (gm1 * 32u + qh) * num_splits + sp;
            if (l1 > 0.0f) {
                const float il1 = 1.0f / l1;
                Po16[idx1 * 16u + d_grp * 2u]      = uint4(as_type<uint2>(bfloat4(ac1[0] * il1)), as_type<uint2>(bfloat4(ac1[1] * il1)));
                Po16[idx1 * 16u + d_grp * 2u + 1u] = uint4(as_type<uint2>(bfloat4(ac1[2] * il1)), as_type<uint2>(bfloat4(ac1[3] * il1)));
            } else {
                Po16[idx1 * 16u + d_grp * 2u]      = uint4(0u);
                Po16[idx1 * 16u + d_grp * 2u + 1u] = uint4(0u);
            }
            if (d_grp == 0u) { PartML[idx1 * 2u] = m1; PartML[idx1 * 2u + 1u] = l1; }
        }
        threadgroup_barrier(mem_flags::mem_device);

        const uint lock_idx = gid.y * 2u + kvh;
        threadgroup uint tg_is_last[1];
        if (tid == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint prev = atomic_fetch_add_explicit(&locks[lock_idx], 1u, memory_order_relaxed);
            if (prev == num_splits - 1u) {
                atomic_store_explicit(&locks[lock_idx], 0u, memory_order_relaxed);
                tg_is_last[0] = 1u;
            } else {
                tg_is_last[0] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_is_last[0] == 0u) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        device coherent(device) float2 *ML2 = reinterpret_cast<device coherent(device) float2 *>(PartML);
        const uint lane_base = tid & 24u;
        const uint base0 = (gm0 * 32u + qh) * num_splits;
        const uint base1 = (gm1 * 32u + qh) * num_splits;
        if (num_splits <= 8u) {
            const float2 ml0 = (d_grp < num_splits) ? ML2[base0 + d_grp] : float2(-INFINITY, 0.0f);
            float lm0 = (ml0.y > 0.0f) ? ml0.x : -INFINITY;
            lm0 = max(lm0, simd_shuffle_xor(lm0, 4));
            lm0 = max(lm0, simd_shuffle_xor(lm0, 2));
            lm0 = max(lm0, simd_shuffle_xor(lm0, 1));
            const float w0_lane = (ml0.y > 0.0f) ? (ml0.y * exp2(ml0.x - lm0)) : 0.0f;
            const float l_sum0 = simd8_sum(w0_lane);

            float w1_lane = 0.0f, l_sum1 = 0.0f;
            if (m_cnt == 2u) {
                const float2 ml1 = (d_grp < num_splits) ? ML2[base1 + d_grp] : float2(-INFINITY, 0.0f);
                float lm1 = (ml1.y > 0.0f) ? ml1.x : -INFINITY;
                lm1 = max(lm1, simd_shuffle_xor(lm1, 4));
                lm1 = max(lm1, simd_shuffle_xor(lm1, 2));
                lm1 = max(lm1, simd_shuffle_xor(lm1, 1));
                w1_lane = (ml1.y > 0.0f) ? (ml1.y * exp2(ml1.x - lm1)) : 0.0f;
                l_sum1 = simd8_sum(w1_lane);
            }

            float4 os0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            float4 os1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            {
                #pragma clang fp reassociate(off)
                uint s = 0u;
                for (; s + 3u < num_splits; s += 4u) {
                    const float wa0 = simd_shuffle(w0_lane, lane_base | s);
                    const float wa1 = simd_shuffle(w0_lane, lane_base | (s + 1u));
                    const float wa2 = simd_shuffle(w0_lane, lane_base | (s + 2u));
                    const float wa3 = simd_shuffle(w0_lane, lane_base | (s + 3u));
                    if (wa0 > 0.0f && wa1 > 0.0f && wa2 > 0.0f && wa3 > 0.0f) {
                        const uint4 a0 = Po16[(base0 + s) * 16u + d_grp * 2u];
                        const uint4 a1 = Po16[(base0 + s + 1u) * 16u + d_grp * 2u];
                        const uint4 a2 = Po16[(base0 + s + 2u) * 16u + d_grp * 2u];
                        const uint4 a3 = Po16[(base0 + s + 3u) * 16u + d_grp * 2u];
                        const uint4 b0 = Po16[(base0 + s) * 16u + d_grp * 2u + 1u];
                        const uint4 b1 = Po16[(base0 + s + 1u) * 16u + d_grp * 2u + 1u];
                        const uint4 b2 = Po16[(base0 + s + 2u) * 16u + d_grp * 2u + 1u];
                        const uint4 b3 = Po16[(base0 + s + 3u) * 16u + d_grp * 2u + 1u];
                        os0[0] = fma(float4(as_type<bfloat4>(a0.xy)), wa0, os0[0]);
                        os0[0] = fma(float4(as_type<bfloat4>(a1.xy)), wa1, os0[0]);
                        os0[0] = fma(float4(as_type<bfloat4>(a2.xy)), wa2, os0[0]);
                        os0[0] = fma(float4(as_type<bfloat4>(a3.xy)), wa3, os0[0]);
                        os0[1] = fma(float4(as_type<bfloat4>(a0.zw)), wa0, os0[1]);
                        os0[1] = fma(float4(as_type<bfloat4>(a1.zw)), wa1, os0[1]);
                        os0[1] = fma(float4(as_type<bfloat4>(a2.zw)), wa2, os0[1]);
                        os0[1] = fma(float4(as_type<bfloat4>(a3.zw)), wa3, os0[1]);
                        os0[2] = fma(float4(as_type<bfloat4>(b0.xy)), wa0, os0[2]);
                        os0[2] = fma(float4(as_type<bfloat4>(b1.xy)), wa1, os0[2]);
                        os0[2] = fma(float4(as_type<bfloat4>(b2.xy)), wa2, os0[2]);
                        os0[2] = fma(float4(as_type<bfloat4>(b3.xy)), wa3, os0[2]);
                        os0[3] = fma(float4(as_type<bfloat4>(b0.zw)), wa0, os0[3]);
                        os0[3] = fma(float4(as_type<bfloat4>(b1.zw)), wa1, os0[3]);
                        os0[3] = fma(float4(as_type<bfloat4>(b2.zw)), wa2, os0[3]);
                        os0[3] = fma(float4(as_type<bfloat4>(b3.zw)), wa3, os0[3]);
                    } else {
                        const float ws[4] = {wa0, wa1, wa2, wa3};
                        #pragma unroll
                        for (uint u = 0u; u < 4u; ++u) {
                            if (ws[u] > 0.0f) {
                                const uint4 p0 = Po16[(base0 + s + u) * 16u + d_grp * 2u];
                                const uint4 p1 = Po16[(base0 + s + u) * 16u + d_grp * 2u + 1u];
                                os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), ws[u], os0[0]);
                                os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), ws[u], os0[1]);
                                os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), ws[u], os0[2]);
                                os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), ws[u], os0[3]);
                            }
                        }
                    }
                    if (m_cnt == 2u) {
                        const float wb0 = simd_shuffle(w1_lane, lane_base | s);
                        const float wb1 = simd_shuffle(w1_lane, lane_base | (s + 1u));
                        const float wb2 = simd_shuffle(w1_lane, lane_base | (s + 2u));
                        const float wb3 = simd_shuffle(w1_lane, lane_base | (s + 3u));
                        if (wb0 > 0.0f && wb1 > 0.0f && wb2 > 0.0f && wb3 > 0.0f) {
                            const uint4 c0 = Po16[(base1 + s) * 16u + d_grp * 2u];
                            const uint4 c1 = Po16[(base1 + s + 1u) * 16u + d_grp * 2u];
                            const uint4 c2 = Po16[(base1 + s + 2u) * 16u + d_grp * 2u];
                            const uint4 c3 = Po16[(base1 + s + 3u) * 16u + d_grp * 2u];
                            const uint4 d0 = Po16[(base1 + s) * 16u + d_grp * 2u + 1u];
                            const uint4 d1 = Po16[(base1 + s + 1u) * 16u + d_grp * 2u + 1u];
                            const uint4 d2 = Po16[(base1 + s + 2u) * 16u + d_grp * 2u + 1u];
                            const uint4 d3 = Po16[(base1 + s + 3u) * 16u + d_grp * 2u + 1u];
                            os1[0] = fma(float4(as_type<bfloat4>(c0.xy)), wb0, os1[0]);
                            os1[0] = fma(float4(as_type<bfloat4>(c1.xy)), wb1, os1[0]);
                            os1[0] = fma(float4(as_type<bfloat4>(c2.xy)), wb2, os1[0]);
                            os1[0] = fma(float4(as_type<bfloat4>(c3.xy)), wb3, os1[0]);
                            os1[1] = fma(float4(as_type<bfloat4>(c0.zw)), wb0, os1[1]);
                            os1[1] = fma(float4(as_type<bfloat4>(c1.zw)), wb1, os1[1]);
                            os1[1] = fma(float4(as_type<bfloat4>(c2.zw)), wb2, os1[1]);
                            os1[1] = fma(float4(as_type<bfloat4>(c3.zw)), wb3, os1[1]);
                            os1[2] = fma(float4(as_type<bfloat4>(d0.xy)), wb0, os1[2]);
                            os1[2] = fma(float4(as_type<bfloat4>(d1.xy)), wb1, os1[2]);
                            os1[2] = fma(float4(as_type<bfloat4>(d2.xy)), wb2, os1[2]);
                            os1[2] = fma(float4(as_type<bfloat4>(d3.xy)), wb3, os1[2]);
                            os1[3] = fma(float4(as_type<bfloat4>(d0.zw)), wb0, os1[3]);
                            os1[3] = fma(float4(as_type<bfloat4>(d1.zw)), wb1, os1[3]);
                            os1[3] = fma(float4(as_type<bfloat4>(d2.zw)), wb2, os1[3]);
                            os1[3] = fma(float4(as_type<bfloat4>(d3.zw)), wb3, os1[3]);
                        } else {
                            const float ws[4] = {wb0, wb1, wb2, wb3};
                            #pragma unroll
                            for (uint u = 0u; u < 4u; ++u) {
                                if (ws[u] > 0.0f) {
                                    const uint4 q0v = Po16[(base1 + s + u) * 16u + d_grp * 2u];
                                    const uint4 q1v = Po16[(base1 + s + u) * 16u + d_grp * 2u + 1u];
                                    os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), ws[u], os1[0]);
                                    os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), ws[u], os1[1]);
                                    os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), ws[u], os1[2]);
                                    os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), ws[u], os1[3]);
                                }
                            }
                        }
                    }
                }
                for (; s < num_splits; ++s) {
                    const float wa = simd_shuffle(w0_lane, lane_base | s);
                    if (wa > 0.0f) {
                        const uint4 p0 = Po16[(base0 + s) * 16u + d_grp * 2u];
                        const uint4 p1 = Po16[(base0 + s) * 16u + d_grp * 2u + 1u];
                        os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), wa, os0[0]);
                        os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), wa, os0[1]);
                        os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), wa, os0[2]);
                        os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), wa, os0[3]);
                    }
                    if (m_cnt == 2u) {
                        const float wb = simd_shuffle(w1_lane, lane_base | s);
                        if (wb > 0.0f) {
                            const uint4 q0v = Po16[(base1 + s) * 16u + d_grp * 2u];
                            const uint4 q1v = Po16[(base1 + s) * 16u + d_grp * 2u + 1u];
                            os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), wb, os1[0]);
                            os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), wb, os1[1]);
                            os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), wb, os1[2]);
                            os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), wb, os1[3]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) { ac0[i] = os0[i]; ac1[i] = os1[i]; }
            l0 = l_sum0; l1 = l_sum1;
        } else {
            float m_max0 = -INFINITY;
            for (uint s = d_grp; s < num_splits; s += 8u) {
                const float2 ml = ML2[base0 + s];
                if (ml.y > 0.0f) m_max0 = max(m_max0, ml.x);
            }
            m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 4));
            m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 2));
            m_max0 = max(m_max0, simd_shuffle_xor(m_max0, 1));
            float4 os0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            float l_sum0 = 0.0f;
            {
                #pragma clang fp reassociate(off)
                for (uint sb = 0u; sb < num_splits; sb += 8u) {
                    const uint s_l = sb + d_grp;
                    const float2 ml = (s_l < num_splits) ? ML2[base0 + s_l] : float2(-INFINITY, 0.0f);
                    const float w_l = (ml.y > 0.0f) ? (ml.y * exp2(ml.x - m_max0)) : 0.0f;
                    l_sum0 += simd8_sum(w_l);
                    const uint lim = min(8u, num_splits - sb);
                    uint k = 0u;
                    for (; k + 3u < lim; k += 4u) {
                        const float wa0 = simd_shuffle(w_l, lane_base | k);
                        const float wa1 = simd_shuffle(w_l, lane_base | (k + 1u));
                        const float wa2 = simd_shuffle(w_l, lane_base | (k + 2u));
                        const float wa3 = simd_shuffle(w_l, lane_base | (k + 3u));
                        if (wa0 > 0.0f && wa1 > 0.0f && wa2 > 0.0f && wa3 > 0.0f) {
                            const uint4 a0 = Po16[(base0 + sb + k) * 16u + d_grp * 2u];
                            const uint4 a1 = Po16[(base0 + sb + k + 1u) * 16u + d_grp * 2u];
                            const uint4 a2 = Po16[(base0 + sb + k + 2u) * 16u + d_grp * 2u];
                            const uint4 a3 = Po16[(base0 + sb + k + 3u) * 16u + d_grp * 2u];
                            const uint4 b0 = Po16[(base0 + sb + k) * 16u + d_grp * 2u + 1u];
                            const uint4 b1 = Po16[(base0 + sb + k + 1u) * 16u + d_grp * 2u + 1u];
                            const uint4 b2 = Po16[(base0 + sb + k + 2u) * 16u + d_grp * 2u + 1u];
                            const uint4 b3 = Po16[(base0 + sb + k + 3u) * 16u + d_grp * 2u + 1u];
                            os0[0] = fma(float4(as_type<bfloat4>(a0.xy)), wa0, os0[0]);
                            os0[0] = fma(float4(as_type<bfloat4>(a1.xy)), wa1, os0[0]);
                            os0[0] = fma(float4(as_type<bfloat4>(a2.xy)), wa2, os0[0]);
                            os0[0] = fma(float4(as_type<bfloat4>(a3.xy)), wa3, os0[0]);
                            os0[1] = fma(float4(as_type<bfloat4>(a0.zw)), wa0, os0[1]);
                            os0[1] = fma(float4(as_type<bfloat4>(a1.zw)), wa1, os0[1]);
                            os0[1] = fma(float4(as_type<bfloat4>(a2.zw)), wa2, os0[1]);
                            os0[1] = fma(float4(as_type<bfloat4>(a3.zw)), wa3, os0[1]);
                            os0[2] = fma(float4(as_type<bfloat4>(b0.xy)), wa0, os0[2]);
                            os0[2] = fma(float4(as_type<bfloat4>(b1.xy)), wa1, os0[2]);
                            os0[2] = fma(float4(as_type<bfloat4>(b2.xy)), wa2, os0[2]);
                            os0[2] = fma(float4(as_type<bfloat4>(b3.xy)), wa3, os0[2]);
                            os0[3] = fma(float4(as_type<bfloat4>(b0.zw)), wa0, os0[3]);
                            os0[3] = fma(float4(as_type<bfloat4>(b1.zw)), wa1, os0[3]);
                            os0[3] = fma(float4(as_type<bfloat4>(b2.zw)), wa2, os0[3]);
                            os0[3] = fma(float4(as_type<bfloat4>(b3.zw)), wa3, os0[3]);
                        } else {
                            const float ws[4] = {wa0, wa1, wa2, wa3};
                            #pragma unroll
                            for (uint u = 0u; u < 4u; ++u) {
                                if (ws[u] > 0.0f) {
                                    const uint4 p0 = Po16[(base0 + sb + k + u) * 16u + d_grp * 2u];
                                    const uint4 p1 = Po16[(base0 + sb + k + u) * 16u + d_grp * 2u + 1u];
                                    os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), ws[u], os0[0]);
                                    os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), ws[u], os0[1]);
                                    os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), ws[u], os0[2]);
                                    os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), ws[u], os0[3]);
                                }
                            }
                        }
                    }
                    for (; k < lim; ++k) {
                        const float wk = simd_shuffle(w_l, lane_base | k);
                        if (wk > 0.0f) {
                            const uint4 p0 = Po16[(base0 + sb + k) * 16u + d_grp * 2u];
                            const uint4 p1 = Po16[(base0 + sb + k) * 16u + d_grp * 2u + 1u];
                            os0[0] = fma(float4(as_type<bfloat4>(p0.xy)), wk, os0[0]);
                            os0[1] = fma(float4(as_type<bfloat4>(p0.zw)), wk, os0[1]);
                            os0[2] = fma(float4(as_type<bfloat4>(p1.xy)), wk, os0[2]);
                            os0[3] = fma(float4(as_type<bfloat4>(p1.zw)), wk, os0[3]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac0[i] = os0[i];
            l0 = l_sum0;
            if (m_cnt == 2u) {
                float m_max1 = -INFINITY;
                for (uint s = d_grp; s < num_splits; s += 8u) {
                    const float2 ml = ML2[base1 + s];
                    if (ml.y > 0.0f) m_max1 = max(m_max1, ml.x);
                }
                m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 4));
                m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 2));
                m_max1 = max(m_max1, simd_shuffle_xor(m_max1, 1));
                float4 os1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
                float l_sum1 = 0.0f;
                {
                    #pragma clang fp reassociate(off)
                    for (uint sb = 0u; sb < num_splits; sb += 8u) {
                        const uint s_l = sb + d_grp;
                        const float2 ml = (s_l < num_splits) ? ML2[base1 + s_l] : float2(-INFINITY, 0.0f);
                        const float w_l = (ml.y > 0.0f) ? (ml.y * exp2(ml.x - m_max1)) : 0.0f;
                        l_sum1 += simd8_sum(w_l);
                        const uint lim = min(8u, num_splits - sb);
                        uint k = 0u;
                        for (; k + 3u < lim; k += 4u) {
                            const float wb0 = simd_shuffle(w_l, lane_base | k);
                            const float wb1 = simd_shuffle(w_l, lane_base | (k + 1u));
                            const float wb2 = simd_shuffle(w_l, lane_base | (k + 2u));
                            const float wb3 = simd_shuffle(w_l, lane_base | (k + 3u));
                            if (wb0 > 0.0f && wb1 > 0.0f && wb2 > 0.0f && wb3 > 0.0f) {
                                const uint4 c0 = Po16[(base1 + sb + k) * 16u + d_grp * 2u];
                                const uint4 c1 = Po16[(base1 + sb + k + 1u) * 16u + d_grp * 2u];
                                const uint4 c2 = Po16[(base1 + sb + k + 2u) * 16u + d_grp * 2u];
                                const uint4 c3 = Po16[(base1 + sb + k + 3u) * 16u + d_grp * 2u];
                                const uint4 d0 = Po16[(base1 + sb + k) * 16u + d_grp * 2u + 1u];
                                const uint4 d1 = Po16[(base1 + sb + k + 1u) * 16u + d_grp * 2u + 1u];
                                const uint4 d2 = Po16[(base1 + sb + k + 2u) * 16u + d_grp * 2u + 1u];
                                const uint4 d3 = Po16[(base1 + sb + k + 3u) * 16u + d_grp * 2u + 1u];
                                os1[0] = fma(float4(as_type<bfloat4>(c0.xy)), wb0, os1[0]);
                                os1[0] = fma(float4(as_type<bfloat4>(c1.xy)), wb1, os1[0]);
                                os1[0] = fma(float4(as_type<bfloat4>(c2.xy)), wb2, os1[0]);
                                os1[0] = fma(float4(as_type<bfloat4>(c3.xy)), wb3, os1[0]);
                                os1[1] = fma(float4(as_type<bfloat4>(c0.zw)), wb0, os1[1]);
                                os1[1] = fma(float4(as_type<bfloat4>(c1.zw)), wb1, os1[1]);
                                os1[1] = fma(float4(as_type<bfloat4>(c2.zw)), wb2, os1[1]);
                                os1[1] = fma(float4(as_type<bfloat4>(c3.zw)), wb3, os1[1]);
                                os1[2] = fma(float4(as_type<bfloat4>(d0.xy)), wb0, os1[2]);
                                os1[2] = fma(float4(as_type<bfloat4>(d1.xy)), wb1, os1[2]);
                                os1[2] = fma(float4(as_type<bfloat4>(d2.xy)), wb2, os1[2]);
                                os1[2] = fma(float4(as_type<bfloat4>(d3.xy)), wb3, os1[2]);
                                os1[3] = fma(float4(as_type<bfloat4>(d0.zw)), wb0, os1[3]);
                                os1[3] = fma(float4(as_type<bfloat4>(d1.zw)), wb1, os1[3]);
                                os1[3] = fma(float4(as_type<bfloat4>(d2.zw)), wb2, os1[3]);
                                os1[3] = fma(float4(as_type<bfloat4>(d3.zw)), wb3, os1[3]);
                            } else {
                                const float ws[4] = {wb0, wb1, wb2, wb3};
                                #pragma unroll
                                for (uint u = 0u; u < 4u; ++u) {
                                    if (ws[u] > 0.0f) {
                                        const uint4 q0v = Po16[(base1 + sb + k + u) * 16u + d_grp * 2u];
                                        const uint4 q1v = Po16[(base1 + sb + k + u) * 16u + d_grp * 2u + 1u];
                                        os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), ws[u], os1[0]);
                                        os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), ws[u], os1[1]);
                                        os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), ws[u], os1[2]);
                                        os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), ws[u], os1[3]);
                                    }
                                }
                            }
                        }
                        for (; k < lim; ++k) {
                            const float wk = simd_shuffle(w_l, lane_base | k);
                            if (wk > 0.0f) {
                                const uint4 q0v = Po16[(base1 + sb + k) * 16u + d_grp * 2u];
                                const uint4 q1v = Po16[(base1 + sb + k) * 16u + d_grp * 2u + 1u];
                                os1[0] = fma(float4(as_type<bfloat4>(q0v.xy)), wk, os1[0]);
                                os1[1] = fma(float4(as_type<bfloat4>(q0v.zw)), wk, os1[1]);
                                os1[2] = fma(float4(as_type<bfloat4>(q1v.xy)), wk, os1[2]);
                                os1[3] = fma(float4(as_type<bfloat4>(q1v.zw)), wk, os1[3]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) ac1[i] = os1[i];
                l1 = l_sum1;
            }
        }
    }

    const float l2e = 1.4426950408889634f;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    const uint row_major_out = p.u[9];
    const bool do_zero = (t16_row_base == 0u && gid.y == 0u && t16_tot >= 2u && t16_tot < padM);
    const uint grp = kvh * 8u + (tid >> 4);

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    device const float4 *G0 = (device const float4 *)Gate + uint64_t(gm0) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 sig0 = 1.0f / (1.0f + exp2(-G0[i] * l2e));
        const bfloat4 ob0 = bfloat4((ac0[i] * inv_l0) * sig0);
        const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
        if (row_major_out != 0u) {
            ((device bfloat4 *)x_t16)[(uint64_t(t16_row_base + gm0) * 4096ull + uint64_t(col)) >> 2] = ob0;
        } else if (t16_tot >= 2u && t16_tot <= 16u) {
            t16_k64_store_bf4_m16(x_t16, t16_row_base + gm0, col, 4096u, ob0);
            if (do_zero) {
                for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
            }
        }
        part_s0 += (float(ob0.x) + float(ob0.y)) + (float(ob0.z) + float(ob0.w));
    }
    const float g256_0 = simd16_sum(part_s0);
    if ((tid & 15u) == 0u) {
        x_sum[uint64_t(gm0) * 16ull + uint64_t(grp)] = g256_0;
        if (do_zero) {
            for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
        }
    }

    if (m_cnt == 2u) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device const float4 *G1 = (device const float4 *)Gate + uint64_t(gm1) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
        float part_s1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 sig1 = 1.0f / (1.0f + exp2(-G1[i] * l2e));
            const bfloat4 ob1 = bfloat4((ac1[i] * inv_l1) * sig1);
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            if (row_major_out != 0u) {
                ((device bfloat4 *)x_t16)[(uint64_t(t16_row_base + gm1) * 4096ull + uint64_t(col)) >> 2] = ob1;
            } else if (t16_tot >= 2u && t16_tot <= 16u) {
                t16_k64_store_bf4_m16(x_t16, t16_row_base + gm1, col, 4096u, ob1);
            }
            part_s1 += (float(ob1.x) + float(ob1.y)) + (float(ob1.z) + float(ob1.w));
        }
        const float g256_1 = simd16_sum(part_s1);
        if ((tid & 15u) == 0u) {
            x_sum[uint64_t(gm1) * 16ull + uint64_t(grp)] = g256_1;
        }
    }
}

namespace sgmatrix {
struct Lane {
    ushort fm;
    ushort fn;
};

__attribute__((always_inline)) inline Lane lane_map(uint lane) {
    const uint qid = lane >> 2;
    Lane l;
    l.fm = ushort((qid & 4u) | ((lane >> 1) & 3u));
    l.fn = ushort(((qid & 2u) << 1) | ((lane & 1u) << 1));
    return l;
}

template <typename T>
__attribute__((always_inline)) inline thread vec<T, 2> &te(thread simdgroup_matrix<T, 8, 8> &m) {
    return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

template <typename T>
__attribute__((always_inline)) inline void mma_acc(thread float2 &c, vec<T, 2> a, vec<T, 2> b) {
    simdgroup_matrix<T, 8, 8> A, B;
    simdgroup_matrix<float, 8, 8> C, D;
    te(A) = a;
    te(B) = b;
    te(C) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = te(D);
}
}

__attribute__((always_inline)) inline uint4 quant_nibble_pairs(uint w) {
    return (uint4(w) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
}

__attribute__((always_inline)) inline bfloat2 unpack_pair_bf(uint pair_u32) {
    return as_type<bfloat2>(pair_u32 | 0x43004300u);
}

template <uint NF, uint IS_GS64>
__attribute__((always_inline)) inline void run_reg_mma_kloop_u2(
    device const vec<bfloat, 8> *X_t16,
    device const uchar          *wp,
    device const half2          *wso,
    device const float          *x_sum,
    uint K,
    uint nt_base,
    uint sg_off,
    uint g0,
    uint g1,
    uint fm,
    uint fn,
    uint c,
    uint xsum_s64,
    thread float2 (&acc)[NF])
{
    const uint G = K >> 8;
    const uint G_sum = (xsum_s64 == 3u) ? (K >> 4) : ((xsum_s64 == 2u) ? (K >> 5) : ((IS_GS64 || xsum_s64 != 0u) ? (K >> 6) : G));

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) acc[nf] = float2(0.0f);
    if (g0 >= g1) return;

    uint nt_nf[NF];
    uint nr_nf[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint local_row = sg_off + nf * 8u + fm;
        nt_nf[nf] = nt_base + (local_row >> 5);
        nr_nf[nf] = local_row & 31u;
    }

    device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G_sum);
    device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G_sum);

    device const uint2 *wp_u2 = reinterpret_cast<device const uint2 *>(wp);
    device const uint2 *pW[NF];
    device const half2 *pWso[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint64_t tidx0 = uint64_t(nt_nf[nf]) * uint64_t(G) + uint64_t(g0);
        pW[nf] = wp_u2 + tidx0 * 512ull + uint64_t(nr_nf[nf]) * 16ull + uint64_t(c);
        pWso[nf] = wso + tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr_nf[nf]);
    }

    uint2 cur[NF], nxt[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = *pW[nf];

    device const vec<bfloat, 8> *xt = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);

    for (uint g = g0; g < g1; ++g) {
        if (IS_GS64 == 0u) {

            float2 sum256;
            if (xsum_s64 == 3u) {
                device const float4 *p0 = reinterpret_cast<device const float4 *>(xs0) + g * 4u;
                device const float4 *p1 = reinterpret_cast<device const float4 *>(xs1) + g * 4u;
                const float4 s0 = (p0[0] + p0[1]) + (p0[2] + p0[3]);
                const float4 s1 = (p1[0] + p1[1]) + (p1[2] + p1[3]);
                sum256 = float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
            } else if (xsum_s64 == 2u) {
                const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
                const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
                const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                const float4 s0 = a0 + b0;
                const float4 s1 = a1 + b1;
                sum256 = float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
            } else if (xsum_s64 != 0u) {
                const float4 v0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 v1 = reinterpret_cast<device const float4 *>(xs1)[g];
                sum256 = float2(((v0.x + v0.y) + v0.z) + v0.w, ((v1.x + v1.y) + v1.z) + v1.w);
            } else {
                sum256 = float2(xs0[g], xs1[g]);
            }
            float2 so_nf[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                so_nf[nf] = float2(*pWso[nf]);
                pWso[nf] += 32u;
            }
            float2 dot_acc[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) dot_acc[nf] = float2(0.0f);

            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        nxt[nf] = pW[nf][(sub + 1u) * 4u];
                    }
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        pW[nf] += 512u;
                        nxt[nf] = *pW[nf];
                    }
                }
                {
                    const vec<bfloat, 8> bq0 = xt[sub * 64u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.w), b0[3]);
                    }
                }
                {
                    const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.w), b1[3]);
                    }
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                const float2 raw_dot = fma(-128.0f, sum256, dot_acc[nf]);
                acc[nf] = fma(sum256, so_nf[nf].y, fma(raw_dot, so_nf[nf].x, acc[nf]));
            }
        } else {
            float2 sums64[4];
            if (xsum_s64 == 2u) {
                const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
                const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
                const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                sums64[0] = float2(a0.x + a0.y, a1.x + a1.y);
                sums64[1] = float2(a0.z + a0.w, a1.z + a1.w);
                sums64[2] = float2(b0.x + b0.y, b1.x + b1.y);
                sums64[3] = float2(b0.z + b0.w, b1.z + b1.w);
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                sums64[0] = float2(vx0.x, vx1.x);
                sums64[1] = float2(vx0.y, vx1.y);
                sums64[2] = float2(vx0.z, vx1.z);
                sums64[3] = float2(vx0.w, vx1.w);
            }
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        nxt[nf] = pW[nf][(sub + 1u) * 4u];
                    }
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        pW[nf] += 512u;
                        nxt[nf] = *pW[nf];
                    }
                }
                float2 so_nf[NF];
                float2 dot_acc[NF];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    so_nf[nf] = float2(pWso[nf][sub * 32u]);
                    dot_acc[nf] = float2(0.0f);
                }
                {
                    const vec<bfloat, 8> bq0 = xt[sub * 64u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p0.w), b0[3]);
                    }
                }
                {
                    const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) {
                        const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_acc[nf], unpack_pair_bf(p1.w), b1[3]);
                    }
                }
                const float2 sum64 = sums64[sub];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const float2 raw_dot = fma(-128.0f, sum64, dot_acc[nf]);
                    acc[nf] = fma(sum64, so_nf[nf].y, fma(raw_dot, so_nf[nf].x, acc[nf]));
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) pWso[nf] += 128u;
        }
    }
}

template <uint NF, uint COLS_TG>
__attribute__((always_inline)) inline bool sal_reduce_f32(
    thread float2 (&acc)[NF],
    device coherent(device) float *PartSal,
    device atomic_uint            *locks,
    uint tile_id,
    uint SK,
    uint sk,
    uint tid,
    uint sg,
    uint fm,
    uint fn,
    threadgroup uint *arrival)
{
    (void)sg; (void)fm; (void)fn;
    if (SK <= 1u) return true;

    constexpr uint64_t TILE_V2 = 128ull * uint64_t(NF);
    device coherent(device) float2 *PartSal2 = reinterpret_cast<device coherent(device) float2 *>(PartSal);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_V2;
    const uint64_t my_base = tile_base + uint64_t(sk) * TILE_V2;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        PartSal2[my_base + uint64_t(nf) * 128ull + uint64_t(tid)] = acc[nf];
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) {
            atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
        }
        *arrival = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != SK - 1u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        float2 tot = float2(0.0f);
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                if (s == sk) {
                    tot = tot + acc[nf];
                } else {
                    const uint64_t sb = tile_base + uint64_t(s) * TILE_V2;
                    tot = tot + PartSal2[sb + uint64_t(nf) * 128ull + uint64_t(tid)];
                }
            }
        }
        acc[nf] = tot;
    }
    return true;
}

template <uint IS_GS64, uint NF = 2u>
kernel void candC_single_sal_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y_out   [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint COLS_TG = 32u * NF;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;

    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_kloop_u2<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, xsum_s64, acc);

    threadgroup uint arrival;
    if (!sal_reduce_f32<NF, COLS_TG>(acc, PartSal, locks, gid.x, SK, sk, tid, sg, fm, fn, &arrival)) return;

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M) {
                float v = acc[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 1u < M) {
                float v = acc[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
    }
}

template [[host_name("candC_bf_u2_n64")]]
kernel void candC_single_sal_impl<0u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_u2_n64")]]
kernel void candC_single_sal_impl<1u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_u2_n32")]]
kernel void candC_single_sal_impl<0u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_u2_n32")]]
kernel void candC_single_sal_impl<1u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

kernel void candC_bf_u2_n64_argmax(
    device const vec<bfloat, 8> *X_t16 [[buffer(0)]],
    device const MGLinearDesc   *descs [[buffer(1)]],
    device float                *PartV [[buffer(2)]],
    device const float          *x_sum [[buffer(3)]],
    device uint                 *PartI [[buffer(4)]],
    constant MGParams           &p     [[buffer(11)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 2u;
    constexpr uint COLS_TG = 64u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_kloop_u2<NF, 0u>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, 0u, G, fm, fn, c, xsum_s64, acc);

    float bv0 = -INFINITY, bv1 = -INFINITY;
    uint bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M) {
                const float v = softcap * tanh(clamp((acc[nf].x * mult) / softcap, -20.0f, 20.0f));
                if (v > bv0 || (v == bv0 && col < bi0)) { bv0 = v; bi0 = col; }
            }
            if (fn + 1u < M) {
                const float v = softcap * tanh(clamp((acc[nf].y * mult) / softcap, -20.0f, 20.0f));
                if (v > bv1 || (v == bv1 && col < bi1)) { bv1 = v; bi1 = col; }
            }
        }
    }
    {
        const float ov0 = simd_shuffle_xor(bv0, 2u); const uint oi0 = simd_shuffle_xor(bi0, 2u);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        const float ov1 = simd_shuffle_xor(bv1, 2u); const uint oi1 = simd_shuffle_xor(bi1, 2u);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
    }
    {
        const float ov0 = simd_shuffle_xor(bv0, 4u); const uint oi0 = simd_shuffle_xor(bi0, 4u);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        const float ov1 = simd_shuffle_xor(bv1, 4u); const uint oi1 = simd_shuffle_xor(bi1, 4u);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
    }
    {
        const float ov0 = simd_shuffle_xor(bv0, 16u); const uint oi0 = simd_shuffle_xor(bi0, 16u);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        const float ov1 = simd_shuffle_xor(bv1, 16u); const uint oi1 = simd_shuffle_xor(bi1, 16u);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
    }
    threadgroup float sg_v[4][8];
    threadgroup uint  sg_i[4][8];
    if (fm == 0u) {
        sg_v[sg][fn] = bv0; sg_i[sg][fn] = bi0;
        sg_v[sg][fn + 1u] = bv1; sg_i[sg][fn + 1u] = bi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M) {
        float fv = sg_v[0][tid];
        uint fi = sg_i[0][tid];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            if (sg_v[s][tid] > fv || (sg_v[s][tid] == fv && sg_i[s][tid] < fi)) {
                fv = sg_v[s][tid]; fi = sg_i[s][tid];
            }
        }
        const uint nTG = (N + COLS_TG - 1u) / COLS_TG;
        const uint64_t idx_out = uint64_t(tid) * uint64_t(nTG) + uint64_t(gid.x);
        PartV[idx_out] = fv;
        PartI[idx_out] = fi;
    }
}

template <uint IS_GS64, uint NF = 2u>
kernel void candC_multi_sal_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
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
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint COLS_TG = 32u * NF;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint n_glob = gid.x * COLS_TG;
    uint pi = 0u;
    uint local_n0 = 0u;
    uint acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) {
            pi = i;
            local_n0 = n_glob - acc_n;
            break;
        }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;

    const uint sg_row_base = local_n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc[NF];
    run_reg_mma_kloop_u2<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, 0u, acc);

    threadgroup uint arrival;
    if (!sal_reduce_f32<NF, COLS_TG>(acc, PartSal, locks, gid.x, SK, sk, tid, sg, fm, fn, &arrival)) return;

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M)      Y[uint64_t(fn)      * uint64_t(N) + uint64_t(col)] = acc[nf].x;
            if (fn + 1u < M) Y[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = acc[nf].y;
        }
    }
}

template [[host_name("candC_bf_multi_u2_n64")]]
kernel void candC_multi_sal_impl<0u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_multi_u2_n64")]]
kernel void candC_multi_sal_impl<1u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_multi_u2_n32")]]
kernel void candC_multi_sal_impl<0u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_multi_u2_n32")]]
kernel void candC_multi_sal_impl<1u, 1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template <uint IS_GS64, uint KS>
kernel void candC_gu_fused_n32_impl(
    device const vec<bfloat, 8> *X_t16     [[buffer(0)]],
    device const MGLinearDesc   *descs     [[buffer(1)]],
    device float                *x_sum_out [[buffer(2)]],
    device const float          *x_sum_in  [[buffer(3)]],
    device bfloat2              *X_t16_out [[buffer(4)]],
    constant MGParams           &p         [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint G_sum = IS_GS64 ? (K >> 6) : G;

    const uint ks = sg >> 2;
    const uint sg_n = sg & 3u;
    const uint g0 = (ks * G) / KS;
    const uint g1 = ((ks + 1u) * G) / KS;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;

    const uint nt = gid.x;
    const uint nr = sg_n * 8u + fm;
    const uint col = n0 + nr;

    float2 acc_g = float2(0.0f);
    float2 acc_u = float2(0.0f);

    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        const uint64_t woff0 = tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);
        device const uint2 *pWg = reinterpret_cast<device const uint2 *>(d_g.wp) + off0;
        device const uint2 *pWu = reinterpret_cast<device const uint2 *>(d_u.wp) + off0;
        device const half2 *pWsoG = d_g.wso + woff0;
        device const half2 *pWsoU = d_u.wso + woff0;
        uint2 cur_g = *pWg;
        uint2 cur_u = *pWu;

        device const float *xs0 = x_sum_in + uint64_t(fn) * uint64_t(G_sum);
        device const float *xs1 = x_sum_in + uint64_t(fn + 1u) * uint64_t(G_sum);
        device const vec<bfloat, 8> *xt = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);

        for (uint g = g0; g < g1; ++g) {
            if (IS_GS64 == 0u) {
                const float2 sum256 = float2(xs0[g], xs1[g]);
                const float2 so_g = float2(*pWsoG); pWsoG += 32u;
                const float2 so_u = float2(*pWsoU); pWsoU += 32u;
                float2 dot_g = float2(0.0f);
                float2 dot_u = float2(0.0f);
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.w), b0[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.w), b0[3]);
                    }
                    {
                        const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.w), b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.w), b1[3]);
                    }
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt += 256u;
                const float2 rg = fma(-128.0f, sum256, dot_g);
                acc_g = fma(sum256, so_g.y, fma(rg, so_g.x, acc_g));
                const float2 ru = fma(-128.0f, sum256, dot_u);
                acc_u = fma(sum256, so_u.y, fma(ru, so_u.x, acc_u));
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float2 sums64[4] = {
                    float2(vx0.x, vx1.x), float2(vx0.y, vx1.y),
                    float2(vx0.z, vx1.z), float2(vx0.w, vx1.w)
                };
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    const float2 so_g = float2(pWsoG[sub * 32u]);
                    const float2 so_u = float2(pWsoU[sub * 32u]);
                    float2 dot_g = float2(0.0f);
                    float2 dot_u = float2(0.0f);
                    {
                        const vec<bfloat, 8> bq0 = xt[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg0.w), b0[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu0.w), b0[3]);
                    }
                    {
                        const vec<bfloat, 8> bq1 = xt[sub * 64u + 32u];
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g, unpack_pair_bf(pg1.w), b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.x), b1[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.y), b1[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.z), b1[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u, unpack_pair_bf(pu1.w), b1[3]);
                    }
                    const float2 sum64 = sums64[sub];
                    const float2 rg = fma(-128.0f, sum64, dot_g);
                    acc_g = fma(sum64, so_g.y, fma(rg, so_g.x, acc_g));
                    const float2 ru = fma(-128.0f, sum64, dot_u);
                    acc_u = fma(sum64, so_u.y, fma(ru, so_u.x, acc_u));
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt += 256u;
                pWsoG += 128u;
                pWsoU += 128u;
            }
        }
    }

    threadgroup float4 sRed[KS - 1u][128];
    const uint loc_tid = (sg_n << 5) | lane;
    if (ks > 0u) {
        sRed[ks - 1u][loc_tid] = float4(acc_g.x, acc_g.y, acc_u.x, acc_u.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sg_s[4][8];
    if (ks == 0u) {
        #pragma unroll
        for (uint k = 1u; k < KS; ++k) {
            const float4 rv = sRed[k - 1u][loc_tid];
            acc_g += rv.xy;
            acc_u += rv.zw;
        }
        float s0 = 0.0f, s1 = 0.0f;
        if (col < N) {
            bfloat v0 = bfloat(0.0f);
            bfloat v1 = bfloat(0.0f);
            if (fn < M) {
                const float g = acc_g.x;
                v0 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u.x);
                s0 = float(v0);
            }
            if (fn + 1u < M) {
                const float g = acc_g.y;
                v1 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u.y);
                s1 = float(v1);
            }
            const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
            X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
        }

        s0 += simd_shuffle_xor(s0, 2u);
        s0 += simd_shuffle_xor(s0, 4u);
        s0 += simd_shuffle_xor(s0, 16u);
        s1 += simd_shuffle_xor(s1, 2u);
        s1 += simd_shuffle_xor(s1, 4u);
        s1 += simd_shuffle_xor(s1, 16u);

        if (fm == 0u) {
            sg_s[sg_n][fn] = s0;
            sg_s[sg_n][fn + 1u] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = N >> 5;
    if (tid < 8u) {
        const float tot = (sg_s[0][tid] + sg_s[1][tid]) + (sg_s[2][tid] + sg_s[3][tid]);
        x_sum_out[uint64_t(tid) * uint64_t(G32) + uint64_t(gid.x)] = tot;
    }
}

template [[host_name("candC_bf_gu_fused_n32")]]
kernel void candC_gu_fused_n32_impl<0u, 4u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_gu_fused_n32")]]
kernel void candC_gu_fused_n32_impl<1u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

template <uint NF, uint IS_GS64>
__attribute__((always_inline)) inline void run_reg_mma_kloop_u2_m16(
    device const vec<bfloat, 8> *X_t16,
    device const uchar          *wp,
    device const half2          *wso,
    device const float          *x_sum,
    uint K,
    uint nt_base,
    uint sg_off,
    uint g0,
    uint g1,
    uint fm,
    uint fn,
    uint c,
    uint xsum_s64,
    thread float2 (&acc0)[NF],
    thread float2 (&acc1)[NF])
{
    const uint G = K >> 8;
    const uint G_sum = (xsum_s64 == 3u) ? (K >> 4) : ((xsum_s64 == 2u) ? (K >> 5) : ((IS_GS64 || xsum_s64 != 0u) ? (K >> 6) : G));

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) { acc0[nf] = float2(0.0f); acc1[nf] = float2(0.0f); }
    if (g0 >= g1) return;

    uint nt_nf[NF];
    uint nr_nf[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint local_row = sg_off + nf * 8u + fm;
        nt_nf[nf] = nt_base + (local_row >> 5);
        nr_nf[nf] = local_row & 31u;
    }

    device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G_sum);
    device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G_sum);
    device const float *xs2 = x_sum + uint64_t(fn + 8u) * uint64_t(G_sum);
    device const float *xs3 = x_sum + uint64_t(fn + 9u) * uint64_t(G_sum);

    device const uint2 *wp_u2 = reinterpret_cast<device const uint2 *>(wp);
    device const uint2 *pW[NF];
    device const half2 *pWso[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint64_t tidx0 = uint64_t(nt_nf[nf]) * uint64_t(G) + uint64_t(g0);
        pW[nf] = wp_u2 + tidx0 * 512ull + uint64_t(nr_nf[nf]) * 16ull + uint64_t(c);
        pWso[nf] = wso + tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr_nf[nf]);
    }

    uint2 cur[NF], nxt[NF];
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = *pW[nf];

    device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
    device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

    for (uint g = g0; g < g1; ++g) {
        if (IS_GS64 == 0u) {
            float2 sum256_0, sum256_1;
            if (xsum_s64 == 3u) {
                device const float4 *p0 = reinterpret_cast<device const float4 *>(xs0) + g * 4u;
                device const float4 *p1 = reinterpret_cast<device const float4 *>(xs1) + g * 4u;
                device const float4 *p2 = reinterpret_cast<device const float4 *>(xs2) + g * 4u;
                device const float4 *p3 = reinterpret_cast<device const float4 *>(xs3) + g * 4u;
                const float4 s0 = (p0[0] + p0[1]) + (p0[2] + p0[3]);
                const float4 s1 = (p1[0] + p1[1]) + (p1[2] + p1[3]);
                const float4 s2 = (p2[0] + p2[1]) + (p2[2] + p2[3]);
                const float4 s3 = (p3[0] + p3[1]) + (p3[2] + p3[3]);
                sum256_0 = float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
                sum256_1 = float2(((s2.x + s2.y) + s2.z) + s2.w, ((s3.x + s3.y) + s3.z) + s3.w);
            } else if (xsum_s64 == 2u) {
                const float4 s0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u] + reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 s1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u] + reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                const float4 s2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u] + reinterpret_cast<device const float4 *>(xs2)[g * 2u + 1u];
                const float4 s3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u] + reinterpret_cast<device const float4 *>(xs3)[g * 2u + 1u];
                sum256_0 = float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
                sum256_1 = float2(((s2.x + s2.y) + s2.z) + s2.w, ((s3.x + s3.y) + s3.z) + s3.w);
            } else if (xsum_s64 != 0u) {
                const float4 v0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 v1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float4 v2 = reinterpret_cast<device const float4 *>(xs2)[g];
                const float4 v3 = reinterpret_cast<device const float4 *>(xs3)[g];
                sum256_0 = float2(((v0.x + v0.y) + v0.z) + v0.w, ((v1.x + v1.y) + v1.z) + v1.w);
                sum256_1 = float2(((v2.x + v2.y) + v2.z) + v2.w, ((v3.x + v3.y) + v3.z) + v3.w);
            } else {
                sum256_0 = float2(xs0[g], xs1[g]);
                sum256_1 = float2(xs2[g], xs3[g]);
            }
            float2 so_nf[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                so_nf[nf] = float2(*pWso[nf]);
                pWso[nf] += 32u;
            }
            float2 dot0[NF], dot1[NF];
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) { dot0[nf] = float2(0.0f); dot1[nf] = float2(0.0f); }

            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) nxt[nf] = pW[nf][(sub + 1u) * 4u];
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) { pW[nf] += 512u; nxt[nf] = *pW[nf]; }
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                    const bfloat2 w0 = unpack_pair_bf(p0.x);
                    const bfloat2 w1 = unpack_pair_bf(p0.y);
                    const bfloat2 w2 = unpack_pair_bf(p0.z);
                    const bfloat2 w3 = unpack_pair_bf(p0.w);
                    const vec<bfloat, 8> bq0 = xt0[sub * 64u];
                    const vec<bfloat, 8> bq1 = xt1[sub * 64u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b0[0]); sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b1[0]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b0[1]); sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b1[1]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b0[2]); sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b1[2]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b0[3]); sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b1[3]);
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                    const bfloat2 w0 = unpack_pair_bf(p1.x);
                    const bfloat2 w1 = unpack_pair_bf(p1.y);
                    const bfloat2 w2 = unpack_pair_bf(p1.z);
                    const bfloat2 w3 = unpack_pair_bf(p1.w);
                    const vec<bfloat, 8> bq0 = xt0[sub * 64u + 32u];
                    const vec<bfloat, 8> bq1 = xt1[sub * 64u + 32u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b0[0]); sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b1[0]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b0[1]); sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b1[1]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b0[2]); sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b1[2]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b0[3]); sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b1[3]);
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt0 += 256u;
            xt1 += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) {
                const float2 r0 = fma(-128.0f, sum256_0, dot0[nf]);
                acc0[nf] = fma(sum256_0, so_nf[nf].y, fma(r0, so_nf[nf].x, acc0[nf]));
                const float2 r1 = fma(-128.0f, sum256_1, dot1[nf]);
                acc1[nf] = fma(sum256_1, so_nf[nf].y, fma(r1, so_nf[nf].x, acc1[nf]));
            }
        } else {
            float2 sums64_0[4], sums64_1[4];
            if (xsum_s64 == 2u) {
                const float4 a0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u];
                const float4 b0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
                const float4 a1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u];
                const float4 b1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
                const float4 a2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u];
                const float4 b2 = reinterpret_cast<device const float4 *>(xs2)[g * 2u + 1u];
                const float4 a3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u];
                const float4 b3 = reinterpret_cast<device const float4 *>(xs3)[g * 2u + 1u];
                sums64_0[0] = float2(a0.x + a0.y, a1.x + a1.y);
                sums64_0[1] = float2(a0.z + a0.w, a1.z + a1.w);
                sums64_0[2] = float2(b0.x + b0.y, b1.x + b1.y);
                sums64_0[3] = float2(b0.z + b0.w, b1.z + b1.w);
                sums64_1[0] = float2(a2.x + a2.y, a3.x + a3.y);
                sums64_1[1] = float2(a2.z + a2.w, a3.z + a3.w);
                sums64_1[2] = float2(b2.x + b2.y, b3.x + b3.y);
                sums64_1[3] = float2(b2.z + b2.w, b3.z + b3.w);
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float4 vx2 = reinterpret_cast<device const float4 *>(xs2)[g];
                const float4 vx3 = reinterpret_cast<device const float4 *>(xs3)[g];
                sums64_0[0] = float2(vx0.x, vx1.x); sums64_0[1] = float2(vx0.y, vx1.y);
                sums64_0[2] = float2(vx0.z, vx1.z); sums64_0[3] = float2(vx0.w, vx1.w);
                sums64_1[0] = float2(vx2.x, vx3.x); sums64_1[1] = float2(vx2.y, vx3.y);
                sums64_1[2] = float2(vx2.z, vx3.z); sums64_1[3] = float2(vx2.w, vx3.w);
            }
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                if (sub < 3u) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) nxt[nf] = pW[nf][(sub + 1u) * 4u];
                } else if (g + 1u < g1) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) { pW[nf] += 512u; nxt[nf] = *pW[nf]; }
                }
                float2 so_nf[NF], dot0[NF], dot1[NF];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    so_nf[nf] = float2(pWso[nf][sub * 32u]);
                    dot0[nf] = float2(0.0f);
                    dot1[nf] = float2(0.0f);
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p0 = quant_nibble_pairs(cur[nf].x);
                    const bfloat2 w0 = unpack_pair_bf(p0.x);
                    const bfloat2 w1 = unpack_pair_bf(p0.y);
                    const bfloat2 w2 = unpack_pair_bf(p0.z);
                    const bfloat2 w3 = unpack_pair_bf(p0.w);
                    const vec<bfloat, 8> bq0 = xt0[sub * 64u];
                    const vec<bfloat, 8> bq1 = xt1[sub * 64u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b0[0]); sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b1[0]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b0[1]); sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b1[1]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b0[2]); sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b1[2]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b0[3]); sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b1[3]);
                }
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const uint4 p1 = quant_nibble_pairs(cur[nf].y);
                    const bfloat2 w0 = unpack_pair_bf(p1.x);
                    const bfloat2 w1 = unpack_pair_bf(p1.y);
                    const bfloat2 w2 = unpack_pair_bf(p1.z);
                    const bfloat2 w3 = unpack_pair_bf(p1.w);
                    const vec<bfloat, 8> bq0 = xt0[sub * 64u + 32u];
                    const vec<bfloat, 8> bq1 = xt1[sub * 64u + 32u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w0, b0[0]); sgmatrix::mma_acc<bfloat>(dot1[nf], w0, b1[0]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w1, b0[1]); sgmatrix::mma_acc<bfloat>(dot1[nf], w1, b1[1]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w2, b0[2]); sgmatrix::mma_acc<bfloat>(dot1[nf], w2, b1[2]);
                    sgmatrix::mma_acc<bfloat>(dot0[nf], w3, b0[3]); sgmatrix::mma_acc<bfloat>(dot1[nf], w3, b1[3]);
                }
                const float2 s64_0 = sums64_0[sub];
                const float2 s64_1 = sums64_1[sub];
                #pragma unroll
                for (uint nf = 0u; nf < NF; ++nf) {
                    const float2 r0 = fma(-128.0f, s64_0, dot0[nf]);
                    acc0[nf] = fma(s64_0, so_nf[nf].y, fma(r0, so_nf[nf].x, acc0[nf]));
                    const float2 r1 = fma(-128.0f, s64_1, dot1[nf]);
                    acc1[nf] = fma(s64_1, so_nf[nf].y, fma(r1, so_nf[nf].x, acc1[nf]));
                }
                if (more) {
                    #pragma unroll
                    for (uint nf = 0u; nf < NF; ++nf) cur[nf] = nxt[nf];
                }
            }
            xt0 += 256u;
            xt1 += 256u;
            #pragma unroll
            for (uint nf = 0u; nf < NF; ++nf) pWso[nf] += 128u;
        }
    }
}

template <uint NF>
__attribute__((always_inline)) inline bool sal_reduce_f32_m16(
    thread float2 (&acc0)[NF],
    thread float2 (&acc1)[NF],
    device coherent(device) float *PartSal,
    device atomic_uint            *locks,
    uint tile_id,
    uint SK,
    uint sk,
    uint tid,
    threadgroup uint *arrival)
{
    if (SK <= 1u) return true;
    constexpr uint64_t TILE_V2 = 256ull * uint64_t(NF);
    device coherent(device) float2 *PartSal2 = reinterpret_cast<device coherent(device) float2 *>(PartSal);
    const uint64_t tile_base = uint64_t(tile_id) * uint64_t(SK) * TILE_V2;
    const uint64_t my_base = tile_base + uint64_t(sk) * TILE_V2;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        PartSal2[my_base + uint64_t(nf * 2u + 0u) * 128ull + uint64_t(tid)] = acc0[nf];
        PartSal2[my_base + uint64_t(nf * 2u + 1u) * 128ull + uint64_t(tid)] = acc1[nf];
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&locks[tile_id], 1u, memory_order_relaxed);
        if (prev == SK - 1u) atomic_store_explicit(&locks[tile_id], 0u, memory_order_relaxed);
        *arrival = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != SK - 1u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        float2 tot0 = float2(0.0f);
        float2 tot1 = float2(0.0f);
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < SK; ++s) {
                if (s == sk) {
                    tot0 = tot0 + acc0[nf];
                    tot1 = tot1 + acc1[nf];
                } else {
                    const uint64_t sb = tile_base + uint64_t(s) * TILE_V2;
                    tot0 = tot0 + PartSal2[sb + uint64_t(nf * 2u + 0u) * 128ull + uint64_t(tid)];
                    tot1 = tot1 + PartSal2[sb + uint64_t(nf * 2u + 1u) * 128ull + uint64_t(tid)];
                }
            }
        }
        acc0[nf] = tot0;
        acc1[nf] = tot1;
    }
    return true;
}

template <uint IS_GS64>
kernel void candC_single_sal_m16_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
    device const MGLinearDesc     *descs   [[buffer(1)]],
    device float                  *Y_out   [[buffer(2)]],
    device const float            *x_sum   [[buffer(3)]],
    device coherent(device) float *PartSal [[buffer(4)]],
    device atomic_uint            *locks   [[buffer(5)]],
    constant MGParams             &p       [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 1u;
    constexpr uint COLS_TG = 32u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint SK = (p.u[8] > 1u) ? p.u[8] : 1u;
    const uint sk = gid.z;
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N || sk >= SK) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc0[NF], acc1[NF];
    run_reg_mma_kloop_u2_m16<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, xsum_s64, acc0, acc1);

    threadgroup uint arrival;
    if (!sal_reduce_f32_m16<NF>(acc0, acc1, PartSal, locks, gid.x, SK, sk, tid, &arrival)) return;

    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M) {
                float v = acc0[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 1u < M) {
                float v = acc0[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 8u < M) {
                float v = acc1[nf].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 9u < M) {
                float v = acc1[nf].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
    }
}

template [[host_name("candC_bf_m16_u2_n64")]]
kernel void candC_single_sal_m16_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_m16_u2_n64")]]
kernel void candC_single_sal_m16_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    device coherent(device) float *, device atomic_uint *, constant MGParams &, uint3, uint, uint, uint);

kernel void candC_bf_m16_u2_n32_argmax(
    device const vec<bfloat, 8> *X_t16 [[buffer(0)]],
    device const MGLinearDesc   *descs [[buffer(1)]],
    device float                *PartV [[buffer(2)]],
    device const float          *x_sum [[buffer(3)]],
    device uint                 *PartI [[buffer(4)]],
    constant MGParams           &p     [[buffer(11)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 1u;
    constexpr uint COLS_TG = 32u;
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint n0 = gid.x * COLS_TG;
    if (n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc0[NF], acc1[NF];
    run_reg_mma_kloop_u2_m16<NF, 0u>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, 0u, G, fm, fn, c, xsum_s64, acc0, acc1);

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    uint bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu, bi2 = 0xFFFFFFFFu, bi3 = 0xFFFFFFFFu;
    const uint col = sg_row_base + fm;
    if (col < N) {
        if (fn < M) { bv0 = softcap * tanh(clamp((acc0[0].x * mult) / softcap, -20.0f, 20.0f)); bi0 = col; }
        if (fn + 1u < M) { bv1 = softcap * tanh(clamp((acc0[0].y * mult) / softcap, -20.0f, 20.0f)); bi1 = col; }
        if (fn + 8u < M) { bv2 = softcap * tanh(clamp((acc1[0].x * mult) / softcap, -20.0f, 20.0f)); bi2 = col; }
        if (fn + 9u < M) { bv3 = softcap * tanh(clamp((acc1[0].y * mult) / softcap, -20.0f, 20.0f)); bi3 = col; }
    }
    {
        const float ov0 = simd_shuffle_xor(bv0, 2u); const uint oi0 = simd_shuffle_xor(bi0, 2u);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        const float ov1 = simd_shuffle_xor(bv1, 2u); const uint oi1 = simd_shuffle_xor(bi1, 2u);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        const float ov2 = simd_shuffle_xor(bv2, 2u); const uint oi2 = simd_shuffle_xor(bi2, 2u);
        if (ov2 > bv2 || (ov2 == bv2 && oi2 < bi2)) { bv2 = ov2; bi2 = oi2; }
        const float ov3 = simd_shuffle_xor(bv3, 2u); const uint oi3 = simd_shuffle_xor(bi3, 2u);
        if (ov3 > bv3 || (ov3 == bv3 && oi3 < bi3)) { bv3 = ov3; bi3 = oi3; }
    }
    {
        const float ov0 = simd_shuffle_xor(bv0, 4u); const uint oi0 = simd_shuffle_xor(bi0, 4u);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        const float ov1 = simd_shuffle_xor(bv1, 4u); const uint oi1 = simd_shuffle_xor(bi1, 4u);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        const float ov2 = simd_shuffle_xor(bv2, 4u); const uint oi2 = simd_shuffle_xor(bi2, 4u);
        if (ov2 > bv2 || (ov2 == bv2 && oi2 < bi2)) { bv2 = ov2; bi2 = oi2; }
        const float ov3 = simd_shuffle_xor(bv3, 4u); const uint oi3 = simd_shuffle_xor(bi3, 4u);
        if (ov3 > bv3 || (ov3 == bv3 && oi3 < bi3)) { bv3 = ov3; bi3 = oi3; }
    }
    {
        const float ov0 = simd_shuffle_xor(bv0, 16u); const uint oi0 = simd_shuffle_xor(bi0, 16u);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        const float ov1 = simd_shuffle_xor(bv1, 16u); const uint oi1 = simd_shuffle_xor(bi1, 16u);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        const float ov2 = simd_shuffle_xor(bv2, 16u); const uint oi2 = simd_shuffle_xor(bi2, 16u);
        if (ov2 > bv2 || (ov2 == bv2 && oi2 < bi2)) { bv2 = ov2; bi2 = oi2; }
        const float ov3 = simd_shuffle_xor(bv3, 16u); const uint oi3 = simd_shuffle_xor(bi3, 16u);
        if (ov3 > bv3 || (ov3 == bv3 && oi3 < bi3)) { bv3 = ov3; bi3 = oi3; }
    }
    threadgroup float sg_v[4][16];
    threadgroup uint  sg_i[4][16];
    if (fm == 0u) {
        sg_v[sg][fn] = bv0; sg_i[sg][fn] = bi0;
        sg_v[sg][fn + 1u] = bv1; sg_i[sg][fn + 1u] = bi1;
        sg_v[sg][fn + 8u] = bv2; sg_i[sg][fn + 8u] = bi2;
        sg_v[sg][fn + 9u] = bv3; sg_i[sg][fn + 9u] = bi3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M) {
        float fv = sg_v[0][tid];
        uint fi = sg_i[0][tid];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            if (sg_v[s][tid] > fv || (sg_v[s][tid] == fv && sg_i[s][tid] < fi)) {
                fv = sg_v[s][tid]; fi = sg_i[s][tid];
            }
        }
        const uint nTG = (N + COLS_TG - 1u) / COLS_TG;
        const uint64_t idx_out = uint64_t(tid) * uint64_t(nTG) + uint64_t(gid.x);
        PartV[idx_out] = fv;
        PartI[idx_out] = fi;
    }
}

template <uint IS_GS64>
kernel void candC_multi_sal_m16_impl(
    device const vec<bfloat, 8>   *X_t16   [[buffer(0)]],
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
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint NF = 1u;
    constexpr uint COLS_TG = 32u;
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint SK = (p.u[4] > 1u) ? p.u[4] : 1u;
    const uint sk = gid.z;
    if (sk >= SK) return;

    const uint n_glob = gid.x * COLS_TG;
    uint pi = 0u, local_n0 = 0u, acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) { pi = i; local_n0 = n_glob - acc_n; break; }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint G = K >> 8;
    const uint g0 = (sk * G) / SK;
    const uint g1 = ((sk + 1u) * G) / SK;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint sg_row_base = local_n0 + sg * (NF * 8u);
    const uint nt_base = sg_row_base >> 5;
    const uint sg_off  = sg_row_base & 31u;

    float2 acc0[NF], acc1[NF];
    run_reg_mma_kloop_u2_m16<NF, IS_GS64>(
        X_t16, d.wp, d.wso, x_sum, K, nt_base, sg_off, g0, g1, fm, fn, c, 0u, acc0, acc1);

    threadgroup uint arrival;
    if (!sal_reduce_f32_m16<NF>(acc0, acc1, PartSal, locks, gid.x, SK, sk, tid, &arrival)) return;

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    #pragma unroll
    for (uint nf = 0u; nf < NF; ++nf) {
        const uint col = sg_row_base + nf * 8u + fm;
        if (col < N) {
            if (fn < M)      Y[uint64_t(fn)      * uint64_t(N) + uint64_t(col)] = acc0[nf].x;
            if (fn + 1u < M) Y[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = acc0[nf].y;
            if (fn + 8u < M) Y[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = acc1[nf].x;
            if (fn + 9u < M) Y[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = acc1[nf].y;
        }
    }
}

template [[host_name("candC_bf_m16_multi_u2_n64")]]
kernel void candC_multi_sal_m16_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_m16_multi_u2_n64")]]
kernel void candC_multi_sal_m16_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, device coherent(device) float *, device atomic_uint *,
    constant MGParams &, uint3, uint, uint, uint);

template <uint IS_GS64, uint KS>
kernel void candC_gu_fused_n32_m16_impl(
    device const vec<bfloat, 8> *X_t16     [[buffer(0)]],
    device const MGLinearDesc   *descs     [[buffer(1)]],
    device float                *x_sum_out [[buffer(2)]],
    device const float          *x_sum_in  [[buffer(3)]],
    device bfloat2              *X_t16_out [[buffer(4)]],
    constant MGParams           &p         [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint G_sum = IS_GS64 ? (K >> 6) : G;

    const uint ks = sg >> 2;
    const uint sg_n = sg & 3u;
    const uint g0 = (ks * G) / KS;
    const uint g1 = ((ks + 1u) * G) / KS;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint nt = gid.x;
    const uint nr = sg_n * 8u + fm;
    const uint col = n0 + nr;

    float2 acc_g0 = float2(0.0f), acc_u0 = float2(0.0f);
    float2 acc_g1 = float2(0.0f), acc_u1 = float2(0.0f);

    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        const uint64_t woff0 = tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);
        device const uint2 *pWg = reinterpret_cast<device const uint2 *>(d_g.wp) + off0;
        device const uint2 *pWu = reinterpret_cast<device const uint2 *>(d_u.wp) + off0;
        device const half2 *pWsoG = d_g.wso + woff0;
        device const half2 *pWsoU = d_u.wso + woff0;
        uint2 cur_g = *pWg;
        uint2 cur_u = *pWu;

        device const float *xs0 = x_sum_in + uint64_t(fn) * uint64_t(G_sum);
        device const float *xs1 = x_sum_in + uint64_t(fn + 1u) * uint64_t(G_sum);
        device const float *xs2 = x_sum_in + uint64_t(fn + 8u) * uint64_t(G_sum);
        device const float *xs3 = x_sum_in + uint64_t(fn + 9u) * uint64_t(G_sum);
        device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
        device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

        for (uint g = g0; g < g1; ++g) {
            if (IS_GS64 == 0u) {
                const float2 sum256_0 = float2(xs0[g], xs1[g]);
                const float2 sum256_1 = float2(xs2[g], xs3[g]);
                const float2 so_g = float2(*pWsoG); pWsoG += 32u;
                const float2 so_u = float2(*pWsoU); pWsoU += 32u;
                float2 dg0 = float2(0.0f), du0 = float2(0.0f);
                float2 dg1 = float2(0.0f), du1 = float2(0.0f);
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        const bfloat2 wg0 = unpack_pair_bf(pg0.x), wg1 = unpack_pair_bf(pg0.y), wg2 = unpack_pair_bf(pg0.z), wg3 = unpack_pair_bf(pg0.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]); sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]); sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]); sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]); sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        const bfloat2 wu0 = unpack_pair_bf(pu0.x), wu1 = unpack_pair_bf(pu0.y), wu2 = unpack_pair_bf(pu0.z), wu3 = unpack_pair_bf(pu0.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]); sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]); sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]); sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]); sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u + 32u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u + 32u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        const bfloat2 wg0 = unpack_pair_bf(pg1.x), wg1 = unpack_pair_bf(pg1.y), wg2 = unpack_pair_bf(pg1.z), wg3 = unpack_pair_bf(pg1.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]); sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]); sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]); sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]); sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        const bfloat2 wu0 = unpack_pair_bf(pu1.x), wu1 = unpack_pair_bf(pu1.y), wu2 = unpack_pair_bf(pu1.z), wu3 = unpack_pair_bf(pu1.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]); sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]); sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]); sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]); sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt0 += 256u; xt1 += 256u;
                acc_g0 = fma(sum256_0, so_g.y, fma(fma(-128.0f, sum256_0, dg0), so_g.x, acc_g0));
                acc_u0 = fma(sum256_0, so_u.y, fma(fma(-128.0f, sum256_0, du0), so_u.x, acc_u0));
                acc_g1 = fma(sum256_1, so_g.y, fma(fma(-128.0f, sum256_1, dg1), so_g.x, acc_g1));
                acc_u1 = fma(sum256_1, so_u.y, fma(fma(-128.0f, sum256_1, du1), so_u.x, acc_u1));
            } else {
                const float4 vx0 = reinterpret_cast<device const float4 *>(xs0)[g];
                const float4 vx1 = reinterpret_cast<device const float4 *>(xs1)[g];
                const float4 vx2 = reinterpret_cast<device const float4 *>(xs2)[g];
                const float4 vx3 = reinterpret_cast<device const float4 *>(xs3)[g];
                const float2 sums64_0[4] = { float2(vx0.x, vx1.x), float2(vx0.y, vx1.y), float2(vx0.z, vx1.z), float2(vx0.w, vx1.w) };
                const float2 sums64_1[4] = { float2(vx2.x, vx3.x), float2(vx2.y, vx3.y), float2(vx2.z, vx3.z), float2(vx2.w, vx3.w) };
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const bool more = (sub < 3u) || (g + 1u < g1);
                    uint2 nxt_g, nxt_u;
                    if (sub < 3u) {
                        nxt_g = pWg[(sub + 1u) * 4u];
                        nxt_u = pWu[(sub + 1u) * 4u];
                    } else if (g + 1u < g1) {
                        pWg += 512u; nxt_g = *pWg;
                        pWu += 512u; nxt_u = *pWu;
                    }
                    const float2 so_g = float2(pWsoG[sub * 32u]);
                    const float2 so_u = float2(pWsoU[sub * 32u]);
                    float2 dg0 = float2(0.0f), du0 = float2(0.0f);
                    float2 dg1 = float2(0.0f), du1 = float2(0.0f);
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg0 = quant_nibble_pairs(cur_g.x);
                        const bfloat2 wg0 = unpack_pair_bf(pg0.x), wg1 = unpack_pair_bf(pg0.y), wg2 = unpack_pair_bf(pg0.z), wg3 = unpack_pair_bf(pg0.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]); sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]); sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]); sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]); sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu0 = quant_nibble_pairs(cur_u.x);
                        const bfloat2 wu0 = unpack_pair_bf(pu0.x), wu1 = unpack_pair_bf(pu0.y), wu2 = unpack_pair_bf(pu0.z), wu3 = unpack_pair_bf(pu0.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]); sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]); sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]); sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]); sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    {
                        const vec<bfloat, 8> bq0 = xt0[sub * 64u + 32u];
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u + 32u];
                        thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const uint4 pg1 = quant_nibble_pairs(cur_g.y);
                        const bfloat2 wg0 = unpack_pair_bf(pg1.x), wg1 = unpack_pair_bf(pg1.y), wg2 = unpack_pair_bf(pg1.z), wg3 = unpack_pair_bf(pg1.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]); sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]); sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]); sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]); sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        const uint4 pu1 = quant_nibble_pairs(cur_u.y);
                        const bfloat2 wu0 = unpack_pair_bf(pu1.x), wu1 = unpack_pair_bf(pu1.y), wu2 = unpack_pair_bf(pu1.z), wu3 = unpack_pair_bf(pu1.w);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]); sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]); sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]); sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]); sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                    const float2 s64_0 = sums64_0[sub];
                    const float2 s64_1 = sums64_1[sub];
                    acc_g0 = fma(s64_0, so_g.y, fma(fma(-128.0f, s64_0, dg0), so_g.x, acc_g0));
                    acc_u0 = fma(s64_0, so_u.y, fma(fma(-128.0f, s64_0, du0), so_u.x, acc_u0));
                    acc_g1 = fma(s64_1, so_g.y, fma(fma(-128.0f, s64_1, dg1), so_g.x, acc_g1));
                    acc_u1 = fma(s64_1, so_u.y, fma(fma(-128.0f, s64_1, du1), so_u.x, acc_u1));
                    if (more) { cur_g = nxt_g; cur_u = nxt_u; }
                }
                xt0 += 256u; xt1 += 256u;
                pWsoG += 128u; pWsoU += 128u;
            }
        }
    }

    threadgroup float sg_s[4][16];
    if (KS > 1u) {
        threadgroup float4 sRed0[KS > 1u ? (KS - 1u) : 1u][128];
        threadgroup float4 sRed1[KS > 1u ? (KS - 1u) : 1u][128];
        const uint loc_tid = (sg_n << 5) | lane;
        if (ks > 0u) {
            sRed0[ks - 1u][loc_tid] = float4(acc_g0.x, acc_g0.y, acc_u0.x, acc_u0.y);
            sRed1[ks - 1u][loc_tid] = float4(acc_g1.x, acc_g1.y, acc_u1.x, acc_u1.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            #pragma unroll
            for (uint k = 1u; k < KS; ++k) {
                const float4 rv0 = sRed0[k - 1u][loc_tid];
                const float4 rv1 = sRed1[k - 1u][loc_tid];
                acc_g0 += rv0.xy; acc_u0 += rv0.zw;
                acc_g1 += rv1.xy; acc_u1 += rv1.zw;
            }
        }
    }
    if (ks == 0u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (col < N) {
            bfloat v0 = bfloat(0.0f), v1 = bfloat(0.0f), v2 = bfloat(0.0f), v3 = bfloat(0.0f);
            if (fn < M) {
                const float g = acc_g0.x;
                v0 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u0.x);
                s0 = float(v0);
            }
            if (fn + 1u < M) {
                const float g = acc_g0.y;
                v1 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u0.y);
                s1 = float(v1);
            }
            if (fn + 8u < M) {
                const float g = acc_g1.x;
                v2 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u1.x);
                s2 = float(v2);
            }
            if (fn + 9u < M) {
                const float g = acc_g1.y;
                v3 = bfloat((g / (1.0f + exp2(-g * 1.4426950408889634f))) * acc_u1.y);
                s3 = float(v3);
            }
            const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
            X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
            X_t16_out[((uint64_t(vec_idx) + uint64_t(N)) << 2) | uint64_t(col & 3u)] = bfloat2(v2, v3);
        }

        s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 16u);
        s1 += simd_shuffle_xor(s1, 2u); s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 16u);
        s2 += simd_shuffle_xor(s2, 2u); s2 += simd_shuffle_xor(s2, 4u); s2 += simd_shuffle_xor(s2, 16u);
        s3 += simd_shuffle_xor(s3, 2u); s3 += simd_shuffle_xor(s3, 4u); s3 += simd_shuffle_xor(s3, 16u);

        if (fm == 0u) {
            sg_s[sg_n][fn] = s0;
            sg_s[sg_n][fn + 1u] = s1;
            sg_s[sg_n][fn + 8u] = s2;
            sg_s[sg_n][fn + 9u] = s3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint G32 = N >> 5;
    if (tid < 16u) {
        const float tot = (sg_s[0][tid] + sg_s[1][tid]) + (sg_s[2][tid] + sg_s[3][tid]);
        x_sum_out[uint64_t(tid) * uint64_t(G32) + uint64_t(gid.x)] = tot;
    }
}

template [[host_name("candC_bf_m16_gu_fused_n32")]]
kernel void candC_gu_fused_n32_m16_impl<0u, 4u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_gs64_m16_gu_fused_n32")]]
kernel void candC_gu_fused_n32_m16_impl<1u, 2u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

__attribute__((always_inline)) inline float2 mg_load_xsum256_pair(
    device const float *xs0, device const float *xs1, uint g, uint xsum_s64)
{
    if (xsum_s64 == 3u) {
        device const float4 *p0 = reinterpret_cast<device const float4 *>(xs0) + g * 4u;
        device const float4 *p1 = reinterpret_cast<device const float4 *>(xs1) + g * 4u;
        const float4 s0 = (p0[0] + p0[1]) + (p0[2] + p0[3]);
        const float4 s1 = (p1[0] + p1[1]) + (p1[2] + p1[3]);
        return float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
    }
    if (xsum_s64 == 2u) {
        const float4 s0 = reinterpret_cast<device const float4 *>(xs0)[g * 2u] + reinterpret_cast<device const float4 *>(xs0)[g * 2u + 1u];
        const float4 s1 = reinterpret_cast<device const float4 *>(xs1)[g * 2u] + reinterpret_cast<device const float4 *>(xs1)[g * 2u + 1u];
        return float2(((s0.x + s0.y) + s0.z) + s0.w, ((s1.x + s1.y) + s1.z) + s1.w);
    }
    if (xsum_s64 != 0u) {
        const float4 v0 = reinterpret_cast<device const float4 *>(xs0)[g];
        const float4 v1 = reinterpret_cast<device const float4 *>(xs1)[g];
        return float2(((v0.x + v0.y) + v0.z) + v0.w, ((v1.x + v1.y) + v1.z) + v1.w);
    }
    return float2(xs0[g], xs1[g]);
}

template <uint IS_M16>
kernel void candC_single_c16_ks4_impl(
    device const vec<bfloat, 8> *X_t16 [[buffer(0)]],
    device const MGLinearDesc   *descs [[buffer(1)]],
    device float                *Y_out [[buffer(2)]],
    device const float          *x_sum [[buffer(3)]],
    constant MGParams           &p     [[buffer(11)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint xsum_s64 = p.u[7];
    const uint n0 = gid.x * 16u;
    if (n0 >= N) return;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint G_sum = (xsum_s64 == 3u) ? (K >> 4) : ((xsum_s64 == 2u) ? (K >> 5) : ((xsum_s64 != 0u) ? (K >> 6) : G));
    const uint ks = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint g0 = (ks * G) >> 2;
    const uint g1 = ((ks + 1u) * G) >> 2;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint col = n0 + sg_n * 8u + fm;
    const uint nt = col >> 5;
    const uint nr = col & 31u;

    float2 a0 = float2(0.0f);
    float2 a1 = float2(0.0f);
    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        device const uint2 *pW = reinterpret_cast<device const uint2 *>(d.wp) + tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        device const half2 *pS = d.wso + tidx0 * 32ull + uint64_t(nr);
        uint2 cw = *pW;
        device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G_sum);
        device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G_sum);
        device const float *xs2 = x_sum + uint64_t(fn + 8u) * uint64_t(G_sum);
        device const float *xs3 = x_sum + uint64_t(fn + 9u) * uint64_t(G_sum);
        device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
        device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

        for (uint g = g0; g < g1; ++g) {
            const float2 sum0 = mg_load_xsum256_pair(xs0, xs1, g, xsum_s64);
            const float2 sum1 = IS_M16 ? mg_load_xsum256_pair(xs2, xs3, g, xsum_s64) : float2(0.0f);
            const float2 so = float2(*pS); pS += 32u;
            float2 d0 = float2(0.0f), d1 = float2(0.0f);
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                uint2 nw;
                if (sub < 3u) nw = pW[(sub + 1u) * 4u];
                else if (g + 1u < g1) { pW += 512u; nw = *pW; }
                #pragma unroll
                for (uint hk = 0u; hk < 2u; ++hk) {
                    const vec<bfloat, 8> bq0 = xt0[sub * 64u + hk * 32u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    const uint4 pq = quant_nibble_pairs(hk == 0u ? cw.x : cw.y);
                    if (IS_M16 == 0u) {
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.w), b0[3]);
                    } else {
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u + hk * 32u];
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const bfloat2 w0 = unpack_pair_bf(pq.x), w1 = unpack_pair_bf(pq.y), w2 = unpack_pair_bf(pq.z), w3 = unpack_pair_bf(pq.w);
                        sgmatrix::mma_acc<bfloat>(d0, w0, b0[0]); sgmatrix::mma_acc<bfloat>(d1, w0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(d0, w1, b0[1]); sgmatrix::mma_acc<bfloat>(d1, w1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(d0, w2, b0[2]); sgmatrix::mma_acc<bfloat>(d1, w2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(d0, w3, b0[3]); sgmatrix::mma_acc<bfloat>(d1, w3, b1[3]);
                    }
                }
                if (more) cw = nw;
            }
            xt0 += 256u; xt1 += 256u;
            a0 = fma(sum0, so.y, fma(fma(-128.0f, sum0, d0), so.x, a0));
            if (IS_M16 != 0u) a1 = fma(sum1, so.y, fma(fma(-128.0f, sum1, d1), so.x, a1));
        }
    }

    threadgroup float4 sR[3][64];
    const uint ltid = (sg_n << 5) | lane;
    if (ks > 0u) sR[ks - 1u][ltid] = float4(a0.x, a0.y, a1.x, a1.y);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks > 0u) return;
    #pragma unroll
    for (uint k = 1u; k < 4u; ++k) {
        const float4 rv = sR[k - 1u][ltid];
        a0 += rv.xy;
        if (IS_M16 != 0u) a1 += rv.zw;
    }
    if (col < N) {
        if (fn < M) {
            float v = a0.x;
            if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
            Y_out[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = v;
        }
        if (fn + 1u < M) {
            float v = a0.y;
            if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
            Y_out[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = v;
        }
        if (IS_M16 != 0u) {
            if (fn + 8u < M) {
                float v = a1.x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = v;
            }
            if (fn + 9u < M) {
                float v = a1.y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = v;
            }
        }
    }
}

template [[host_name("candC_bf_single_c16_ks4")]]
kernel void candC_single_c16_ks4_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3, uint, uint);

template [[host_name("candC_bf_m16_single_c16_ks4")]]
kernel void candC_single_c16_ks4_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint3, uint, uint);

template <uint IS_M16>
kernel void candC_multi_c16_ks4_impl(
    device const vec<bfloat, 8> *X_t16 [[buffer(0)]],
    device const MGLinearDesc   *descs [[buffer(1)]],
    device float                *Y0    [[buffer(2)]],
    device float                *Y1    [[buffer(3)]],
    device float                *Y2    [[buffer(4)]],
    device float                *Y3    [[buffer(5)]],
    device const float          *x_sum [[buffer(6)]],
    constant MGParams           &p     [[buffer(11)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];

    const uint n_glob = gid.x * 16u;
    uint pi = 0u, local_n0 = 0u, acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) { pi = i; local_n0 = n_glob - acc_n; break; }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint G = K >> 8;
    const uint ks = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint g0 = (ks * G) >> 2;
    const uint g1 = ((ks + 1u) * G) >> 2;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint col = local_n0 + sg_n * 8u + fm;
    const uint nt = col >> 5;
    const uint nr = col & 31u;

    float2 a0 = float2(0.0f);
    float2 a1 = float2(0.0f);
    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        device const uint2 *pW = reinterpret_cast<device const uint2 *>(d.wp) + tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        device const half2 *pS = d.wso + tidx0 * 32ull + uint64_t(nr);
        uint2 cw = *pW;
        device const float *xs0 = x_sum + uint64_t(fn) * uint64_t(G);
        device const float *xs1 = x_sum + uint64_t(fn + 1u) * uint64_t(G);
        device const float *xs2 = x_sum + uint64_t(fn + 8u) * uint64_t(G);
        device const float *xs3 = x_sum + uint64_t(fn + 9u) * uint64_t(G);
        device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
        device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

        for (uint g = g0; g < g1; ++g) {
            const float2 sum0 = float2(xs0[g], xs1[g]);
            const float2 sum1 = IS_M16 ? float2(xs2[g], xs3[g]) : float2(0.0f);
            const float2 so = float2(*pS); pS += 32u;
            float2 d0 = float2(0.0f), d1 = float2(0.0f);
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                uint2 nw;
                if (sub < 3u) nw = pW[(sub + 1u) * 4u];
                else if (g + 1u < g1) { pW += 512u; nw = *pW; }
                #pragma unroll
                for (uint hk = 0u; hk < 2u; ++hk) {
                    const vec<bfloat, 8> bq0 = xt0[sub * 64u + hk * 32u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    const uint4 pq = quant_nibble_pairs(hk == 0u ? cw.x : cw.y);
                    if (IS_M16 == 0u) {
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(d0, unpack_pair_bf(pq.w), b0[3]);
                    } else {
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u + hk * 32u];
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const bfloat2 w0 = unpack_pair_bf(pq.x), w1 = unpack_pair_bf(pq.y), w2 = unpack_pair_bf(pq.z), w3 = unpack_pair_bf(pq.w);
                        sgmatrix::mma_acc<bfloat>(d0, w0, b0[0]); sgmatrix::mma_acc<bfloat>(d1, w0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(d0, w1, b0[1]); sgmatrix::mma_acc<bfloat>(d1, w1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(d0, w2, b0[2]); sgmatrix::mma_acc<bfloat>(d1, w2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(d0, w3, b0[3]); sgmatrix::mma_acc<bfloat>(d1, w3, b1[3]);
                    }
                }
                if (more) cw = nw;
            }
            xt0 += 256u; xt1 += 256u;
            a0 = fma(sum0, so.y, fma(fma(-128.0f, sum0, d0), so.x, a0));
            if (IS_M16 != 0u) a1 = fma(sum1, so.y, fma(fma(-128.0f, sum1, d1), so.x, a1));
        }
    }

    threadgroup float4 sR[3][64];
    const uint ltid = (sg_n << 5) | lane;
    if (ks > 0u) sR[ks - 1u][ltid] = float4(a0.x, a0.y, a1.x, a1.y);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks > 0u) return;
    #pragma unroll
    for (uint k = 1u; k < 4u; ++k) {
        const float4 rv = sR[k - 1u][ltid];
        a0 += rv.xy;
        if (IS_M16 != 0u) a1 += rv.zw;
    }
    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    if (col < N) {
        if (fn < M) Y[uint64_t(fn) * uint64_t(N) + uint64_t(col)] = a0.x;
        if (fn + 1u < M) Y[uint64_t(fn + 1u) * uint64_t(N) + uint64_t(col)] = a0.y;
        if (IS_M16 != 0u) {
            if (fn + 8u < M) Y[uint64_t(fn + 8u) * uint64_t(N) + uint64_t(col)] = a1.x;
            if (fn + 9u < M) Y[uint64_t(fn + 9u) * uint64_t(N) + uint64_t(col)] = a1.y;
        }
    }
}

template [[host_name("candC_bf_multi_c16_ks4")]]
kernel void candC_multi_c16_ks4_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, constant MGParams &, uint3, uint, uint);

template [[host_name("candC_bf_m16_multi_c16_ks4")]]
kernel void candC_multi_c16_ks4_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, constant MGParams &, uint3, uint, uint);

template <uint IS_M16>
kernel void candC_gu_fused_c16_ks4_impl(
    device const vec<bfloat, 8> *X_t16     [[buffer(0)]],
    device const MGLinearDesc   *descs     [[buffer(1)]],
    device float                *x_sum_out [[buffer(2)]],
    device const float          *x_sum_in  [[buffer(3)]],
    device bfloat2              *X_t16_out [[buffer(4)]],
    constant MGParams           &p         [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint n0 = gid.x * 16u;
    if (n0 >= N) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint ks = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint g0 = (ks * G) >> 2;
    const uint g1 = ((ks + 1u) * G) >> 2;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint col = n0 + sg_n * 8u + fm;
    const uint nt = col >> 5;
    const uint nr = col & 31u;

    float2 ag0 = float2(0.0f), au0 = float2(0.0f);
    float2 ag1 = float2(0.0f), au1 = float2(0.0f);
    if (g0 < g1) {
        const uint64_t tidx0 = uint64_t(nt) * uint64_t(G) + uint64_t(g0);
        const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
        const uint64_t woff0 = tidx0 * 32ull + uint64_t(nr);
        device const uint2 *pWg = reinterpret_cast<device const uint2 *>(d_g.wp) + off0;
        device const uint2 *pWu = reinterpret_cast<device const uint2 *>(d_u.wp) + off0;
        device const half2 *pSg = d_g.wso + woff0;
        device const half2 *pSu = d_u.wso + woff0;
        uint2 cg = *pWg, cu = *pWu;

        device const float *xs0 = x_sum_in + uint64_t(fn) * uint64_t(G);
        device const float *xs1 = x_sum_in + uint64_t(fn + 1u) * uint64_t(G);
        device const float *xs2 = x_sum_in + uint64_t(fn + 8u) * uint64_t(G);
        device const float *xs3 = x_sum_in + uint64_t(fn + 9u) * uint64_t(G);
        device const vec<bfloat, 8> *xt0 = X_t16 + uint64_t(g0) * 256ull + uint64_t(fm * 4u + c);
        device const vec<bfloat, 8> *xt1 = xt0 + uint64_t(K);

        for (uint g = g0; g < g1; ++g) {
            const float2 sum0 = float2(xs0[g], xs1[g]);
            const float2 sum1 = IS_M16 ? float2(xs2[g], xs3[g]) : float2(0.0f);
            const float2 sog = float2(*pSg); pSg += 32u;
            const float2 sou = float2(*pSu); pSu += 32u;
            float2 dg0 = float2(0.0f), du0 = float2(0.0f);
            float2 dg1 = float2(0.0f), du1 = float2(0.0f);
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const bool more = (sub < 3u) || (g + 1u < g1);
                uint2 ng, nu;
                if (sub < 3u) { ng = pWg[(sub + 1u) * 4u]; nu = pWu[(sub + 1u) * 4u]; }
                else if (g + 1u < g1) { pWg += 512u; ng = *pWg; pWu += 512u; nu = *pWu; }
                #pragma unroll
                for (uint hk = 0u; hk < 2u; ++hk) {
                    const vec<bfloat, 8> bq0 = xt0[sub * 64u + hk * 32u];
                    thread const bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
                    const uint4 pg = quant_nibble_pairs(hk == 0u ? cg.x : cg.y);
                    const uint4 pu = quant_nibble_pairs(hk == 0u ? cu.x : cu.y);
                    if (IS_M16 == 0u) {
                        sgmatrix::mma_acc<bfloat>(dg0, unpack_pair_bf(pg.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(du0, unpack_pair_bf(pu.x), b0[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, unpack_pair_bf(pg.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(du0, unpack_pair_bf(pu.y), b0[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, unpack_pair_bf(pg.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(du0, unpack_pair_bf(pu.z), b0[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, unpack_pair_bf(pg.w), b0[3]);
                        sgmatrix::mma_acc<bfloat>(du0, unpack_pair_bf(pu.w), b0[3]);
                    } else {
                        const vec<bfloat, 8> bq1 = xt1[sub * 64u + hk * 32u];
                        thread const bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
                        const bfloat2 wg0 = unpack_pair_bf(pg.x), wg1 = unpack_pair_bf(pg.y), wg2 = unpack_pair_bf(pg.z), wg3 = unpack_pair_bf(pg.w);
                        const bfloat2 wu0 = unpack_pair_bf(pu.x), wu1 = unpack_pair_bf(pu.y), wu2 = unpack_pair_bf(pu.z), wu3 = unpack_pair_bf(pu.w);
                        sgmatrix::mma_acc<bfloat>(dg0, wg0, b0[0]); sgmatrix::mma_acc<bfloat>(dg1, wg0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(du0, wu0, b0[0]); sgmatrix::mma_acc<bfloat>(du1, wu0, b1[0]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg1, b0[1]); sgmatrix::mma_acc<bfloat>(dg1, wg1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(du0, wu1, b0[1]); sgmatrix::mma_acc<bfloat>(du1, wu1, b1[1]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg2, b0[2]); sgmatrix::mma_acc<bfloat>(dg1, wg2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(du0, wu2, b0[2]); sgmatrix::mma_acc<bfloat>(du1, wu2, b1[2]);
                        sgmatrix::mma_acc<bfloat>(dg0, wg3, b0[3]); sgmatrix::mma_acc<bfloat>(dg1, wg3, b1[3]);
                        sgmatrix::mma_acc<bfloat>(du0, wu3, b0[3]); sgmatrix::mma_acc<bfloat>(du1, wu3, b1[3]);
                    }
                }
                if (more) { cg = ng; cu = nu; }
            }
            xt0 += 256u; xt1 += 256u;
            ag0 = fma(sum0, sog.y, fma(fma(-128.0f, sum0, dg0), sog.x, ag0));
            au0 = fma(sum0, sou.y, fma(fma(-128.0f, sum0, du0), sou.x, au0));
            if (IS_M16 != 0u) {
                ag1 = fma(sum1, sog.y, fma(fma(-128.0f, sum1, dg1), sog.x, ag1));
                au1 = fma(sum1, sou.y, fma(fma(-128.0f, sum1, du1), sou.x, au1));
            }
        }
    }

    threadgroup float4 sR0[3][64];
    threadgroup float4 sR1[IS_M16 ? 3 : 1][IS_M16 ? 64 : 1];
    threadgroup float sg_s[2][IS_M16 ? 16 : 8];
    const uint ltid = (sg_n << 5) | lane;
    if (ks > 0u) {
        sR0[ks - 1u][ltid] = float4(ag0.x, ag0.y, au0.x, au0.y);
        if (IS_M16 != 0u) sR1[ks - 1u][ltid] = float4(ag1.x, ag1.y, au1.x, au1.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ks == 0u) {
        #pragma unroll
        for (uint k = 1u; k < 4u; ++k) {
            const float4 rv0 = sR0[k - 1u][ltid];
            ag0 += rv0.xy; au0 += rv0.zw;
            if (IS_M16 != 0u) {
                const float4 rv1 = sR1[k - 1u][ltid];
                ag1 += rv1.xy; au1 += rv1.zw;
            }
        }
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const float l2e = 1.4426950408889634f;
        if (col < N) {
            bfloat v0 = bfloat(0.0f), v1 = bfloat(0.0f), v2 = bfloat(0.0f), v3 = bfloat(0.0f);
            if (fn < M) {
                const float g = ag0.x;
                v0 = bfloat((g / (1.0f + exp2(-g * l2e))) * au0.x);
                s0 = float(v0);
            }
            if (fn + 1u < M) {
                const float g = ag0.y;
                v1 = bfloat((g / (1.0f + exp2(-g * l2e))) * au0.y);
                s1 = float(v1);
            }
            const uint vec_idx = (col & ~63u) | (((col >> 3) & 1u) << 5) | (((col >> 4) & 3u) << 3) | (((col >> 2) & 1u) << 2) | c;
            X_t16_out[(uint64_t(vec_idx) << 2) | uint64_t(col & 3u)] = bfloat2(v0, v1);
            if (IS_M16 != 0u) {
                if (fn + 8u < M) {
                    const float g = ag1.x;
                    v2 = bfloat((g / (1.0f + exp2(-g * l2e))) * au1.x);
                    s2 = float(v2);
                }
                if (fn + 9u < M) {
                    const float g = ag1.y;
                    v3 = bfloat((g / (1.0f + exp2(-g * l2e))) * au1.y);
                    s3 = float(v3);
                }
                X_t16_out[((uint64_t(vec_idx) + uint64_t(N)) << 2) | uint64_t(col & 3u)] = bfloat2(v2, v3);
            }
        }
        s0 += simd_shuffle_xor(s0, 2u); s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 16u);
        s1 += simd_shuffle_xor(s1, 2u); s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 16u);
        if (IS_M16 != 0u) {
            s2 += simd_shuffle_xor(s2, 2u); s2 += simd_shuffle_xor(s2, 4u); s2 += simd_shuffle_xor(s2, 16u);
            s3 += simd_shuffle_xor(s3, 2u); s3 += simd_shuffle_xor(s3, 4u); s3 += simd_shuffle_xor(s3, 16u);
        }
        if (fm == 0u) {
            sg_s[sg_n][fn] = s0;
            sg_s[sg_n][fn + 1u] = s1;
            if (IS_M16 != 0u) {
                sg_s[sg_n][fn + 8u] = s2;
                sg_s[sg_n][fn + 9u] = s3;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint RCNT = IS_M16 ? 16u : 8u;
    const uint G16 = N >> 4;
    if (tid < RCNT) {
        x_sum_out[uint64_t(tid) * uint64_t(G16) + uint64_t(gid.x)] = sg_s[0][tid] + sg_s[1][tid];
    }
}

template [[host_name("candC_bf_gu_fused_c16_ks4")]]
kernel void candC_gu_fused_c16_ks4_impl<0u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

template [[host_name("candC_bf_m16_gu_fused_c16_ks4")]]
kernel void candC_gu_fused_c16_ks4_impl<1u>(
    device const vec<bfloat, 8> *, device const MGLinearDesc *,
    device float *, device const float *, device bfloat2 *,
    constant MGParams &, uint3, uint, uint, uint);

template <uint IS_GS64>
kernel void mg_q4_pf_m32_impl(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y_out  [[buffer(2)]],
    device const float        *x_sum  [[buffer(3)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_idx = p.u[3];
    const uint apply_softcap = p.u[4];
    const float mult = as_type<float>(p.u[5]);
    const float softcap = as_type<float>(p.u[6]);
    const uint nt0 = gid.x * 2u;
    const uint n0 = nt0 * 32u;
    const uint m0 = gid.y * 32u;
    if (n0 >= N || m0 >= M) return;
    const bool has1 = (n0 + 32u < N);
    const uint nt1 = has1 ? (nt0 + 1u) : nt0;

    const MGLinearDesc d = descs[desc_idx];
    const uint G = K >> 8;
    const uint G_sum = IS_GS64 ? (K >> 6) : G;
    const uint64_t k4 = uint64_t(K >> 2);
    device const bfloat4 *X4 = reinterpret_cast<device const bfloat4 *>(X_bf16);

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint nr = sg * 8u + fm;
    const uint col0 = n0 + nr;
    const uint col1 = n0 + 32u + nr;

    const uint64_t tidx0 = uint64_t(nt0) * uint64_t(G);
    const uint64_t tidx1 = uint64_t(nt1) * uint64_t(G);
    device const uint2 *pW0 = reinterpret_cast<device const uint2 *>(d.wp) + tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
    device const uint2 *pW1 = reinterpret_cast<device const uint2 *>(d.wp) + tidx1 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
    device const half2 *pWso0 = d.wso + tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);
    device const half2 *pWso1 = d.wso + tidx1 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);

    const uint r_loc = tid >> 4;
    const uint c4_loc = tid & 15u;
    const uint col_loc = c4_loc << 2;
    const uint s_vec = (((col_loc >> 3) & 1u) << 5) | (((col_loc >> 4) & 3u) << 3) | (((col_loc >> 2) & 1u) << 2) | (r_loc >> 1);
    const uint s_base = (s_vec << 3) | (r_loc & 1u);

    threadgroup vec<bfloat, 8> sX[2][4][64];
    float2 acc0[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    float2 acc1[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };

    for (uint g = 0u; g < G; ++g) {
        if (IS_GS64 == 0u) {
            float2 sum256[4];
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint r0 = m0 + s * 8u + fn;
                const uint r1 = r0 + 1u;
                sum256[s] = float2(
                    (r0 < M) ? x_sum[uint64_t(r0) * uint64_t(G_sum) + uint64_t(g)] : 0.0f,
                    (r1 < M) ? x_sum[uint64_t(r1) * uint64_t(G_sum) + uint64_t(g)] : 0.0f);
            }
            const float2 so0 = float2(*pWso0); pWso0 += 32u;
            const float2 so1 = float2(*pWso1); pWso1 += 32u;
            float2 dot0[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
            float2 dot1[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint buf = sub & 1u;
                const uint k4_off = (g << 6) + (sub << 4) + c4_loc;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint gm = m0 + s * 8u + r_loc;
                    const bfloat4 xv = (gm < M) ? X4[uint64_t(gm) * k4 + uint64_t(k4_off)] : bfloat4(0.0bf);
                    threadgroup bfloat *sb = reinterpret_cast<threadgroup bfloat *>(sX[buf][s]);
                    sb[s_base + 0u] = xv.x;
                    sb[s_base + 2u] = xv.y;
                    sb[s_base + 4u] = xv.z;
                    sb[s_base + 6u] = xv.w;
                }
                const uint2 w0_cur = pW0[sub * 4u];
                const uint2 w1_cur = pW1[sub * 4u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.x);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.x);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.y);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.y);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][32u + fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
            }
            pW0 += 512u;
            pW1 += 512u;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                acc0[s] = fma(sum256[s], so0.y, fma(fma(-128.0f, sum256[s], dot0[s]), so0.x, acc0[s]));
                acc1[s] = fma(sum256[s], so1.y, fma(fma(-128.0f, sum256[s], dot1[s]), so1.x, acc1[s]));
            }
        } else {
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint buf = sub & 1u;
                const uint k4_off = (g << 6) + (sub << 4) + c4_loc;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint gm = m0 + s * 8u + r_loc;
                    const bfloat4 xv = (gm < M) ? X4[uint64_t(gm) * k4 + uint64_t(k4_off)] : bfloat4(0.0bf);
                    threadgroup bfloat *sb = reinterpret_cast<threadgroup bfloat *>(sX[buf][s]);
                    sb[s_base + 0u] = xv.x;
                    sb[s_base + 2u] = xv.y;
                    sb[s_base + 4u] = xv.z;
                    sb[s_base + 6u] = xv.w;
                }
                const uint2 w0_cur = pW0[sub * 4u];
                const uint2 w1_cur = pW1[sub * 4u];
                const float2 so0 = float2(pWso0[sub * 32u]);
                const float2 so1 = float2(pWso1[sub * 32u]);
                float2 dot0[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
                float2 dot1[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.x);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.x);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.y);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.y);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][32u + fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint r0 = m0 + s * 8u + fn;
                    const uint r1 = r0 + 1u;
                    const float2 sum64 = float2(
                        (r0 < M) ? x_sum[uint64_t(r0) * uint64_t(G_sum) + uint64_t(g * 4u + sub)] : 0.0f,
                        (r1 < M) ? x_sum[uint64_t(r1) * uint64_t(G_sum) + uint64_t(g * 4u + sub)] : 0.0f);
                    acc0[s] = fma(sum64, so0.y, fma(fma(-128.0f, sum64, dot0[s]), so0.x, acc0[s]));
                    acc1[s] = fma(sum64, so1.y, fma(fma(-128.0f, sum64, dot1[s]), so1.x, acc1[s]));
                }
            }
            pW0 += 512u; pW1 += 512u;
            pWso0 += 128u; pWso1 += 128u;
        }
    }

    if (col0 < N) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r0 = m0 + s * 8u + fn;
            const uint r1 = r0 + 1u;
            if (r0 < M) {
                float v = acc0[s].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(r0) * uint64_t(N) + uint64_t(col0)] = v;
            }
            if (r1 < M) {
                float v = acc0[s].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(r1) * uint64_t(N) + uint64_t(col0)] = v;
            }
        }
    }
    if (has1 && col1 < N) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r0 = m0 + s * 8u + fn;
            const uint r1 = r0 + 1u;
            if (r0 < M) {
                float v = acc1[s].x;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(r0) * uint64_t(N) + uint64_t(col1)] = v;
            }
            if (r1 < M) {
                float v = acc1[s].y;
                if (apply_softcap != 0u) v = softcap * tanh(clamp((v * mult) / softcap, -20.0f, 20.0f));
                Y_out[uint64_t(r1) * uint64_t(N) + uint64_t(col1)] = v;
            }
        }
    }
}

template [[host_name("mg_q4_pf_m32")]]
kernel void mg_q4_pf_m32_impl<0u>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2, uint, uint, uint);

template [[host_name("mg_q4_gs64_pf_m32")]]
kernel void mg_q4_pf_m32_impl<1u>(
    device const bfloat *, device const MGLinearDesc *, device float *, device const float *,
    constant MGParams &, uint2, uint, uint, uint);

template <uint IS_GS64>
kernel void mg_q4_multi_pf_m32_impl(
    device const bfloat       *X_bf16 [[buffer(0)]],
    device const MGLinearDesc *descs  [[buffer(1)]],
    device float              *Y0     [[buffer(2)]],
    device float              *Y1     [[buffer(3)]],
    device float              *Y2     [[buffer(4)]],
    device float              *Y3     [[buffer(5)]],
    device const float        *x_sum  [[buffer(6)]],
    constant MGParams         &p      [[buffer(11)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint K = p.u[1];
    const uint n_projs = p.u[2];
    const uint desc_base = p.u[3];
    const uint m0 = gid.y * 32u;
    if (m0 >= M) return;

    const uint n_glob = gid.x * 64u;
    uint pi = 0u, local_n0 = 0u, acc_n = 0u;
    for (uint i = 0u; i < n_projs; ++i) {
        const uint Ni = descs[desc_base + i].N;
        if (n_glob < acc_n + Ni) {
            pi = i;
            local_n0 = n_glob - acc_n;
            break;
        }
        acc_n += Ni;
    }
    const MGLinearDesc d = descs[desc_base + pi];
    const uint N = d.N;
    if (local_n0 >= N) return;

    const uint nt0 = local_n0 >> 5;
    const bool has1 = (local_n0 + 32u < N);
    const uint nt1 = has1 ? (nt0 + 1u) : nt0;
    const uint G = K >> 8;
    const uint G_sum = IS_GS64 ? (K >> 6) : G;
    const uint64_t k4 = uint64_t(K >> 2);
    device const bfloat4 *X4 = reinterpret_cast<device const bfloat4 *>(X_bf16);

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint nr = sg * 8u + fm;
    const uint col0 = local_n0 + nr;
    const uint col1 = local_n0 + 32u + nr;

    const uint64_t tidx0 = uint64_t(nt0) * uint64_t(G);
    const uint64_t tidx1 = uint64_t(nt1) * uint64_t(G);
    device const uint2 *pW0 = reinterpret_cast<device const uint2 *>(d.wp) + tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
    device const uint2 *pW1 = reinterpret_cast<device const uint2 *>(d.wp) + tidx1 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
    device const half2 *pWso0 = d.wso + tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);
    device const half2 *pWso1 = d.wso + tidx1 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);

    const uint r_loc = tid >> 4;
    const uint c4_loc = tid & 15u;
    const uint col_loc = c4_loc << 2;
    const uint s_vec = (((col_loc >> 3) & 1u) << 5) | (((col_loc >> 4) & 3u) << 3) | (((col_loc >> 2) & 1u) << 2) | (r_loc >> 1);
    const uint s_base = (s_vec << 3) | (r_loc & 1u);

    threadgroup vec<bfloat, 8> sX[2][4][64];
    float2 acc0[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    float2 acc1[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };

    for (uint g = 0u; g < G; ++g) {
        if (IS_GS64 == 0u) {
            float2 sum256[4];
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint r0 = m0 + s * 8u + fn;
                const uint r1 = r0 + 1u;
                sum256[s] = float2(
                    (r0 < M) ? x_sum[uint64_t(r0) * uint64_t(G_sum) + uint64_t(g)] : 0.0f,
                    (r1 < M) ? x_sum[uint64_t(r1) * uint64_t(G_sum) + uint64_t(g)] : 0.0f);
            }
            const float2 so0 = float2(*pWso0); pWso0 += 32u;
            const float2 so1 = float2(*pWso1); pWso1 += 32u;
            float2 dot0[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
            float2 dot1[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint buf = sub & 1u;
                const uint k4_off = (g << 6) + (sub << 4) + c4_loc;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint gm = m0 + s * 8u + r_loc;
                    const bfloat4 xv = (gm < M) ? X4[uint64_t(gm) * k4 + uint64_t(k4_off)] : bfloat4(0.0bf);
                    threadgroup bfloat *sb = reinterpret_cast<threadgroup bfloat *>(sX[buf][s]);
                    sb[s_base + 0u] = xv.x;
                    sb[s_base + 2u] = xv.y;
                    sb[s_base + 4u] = xv.z;
                    sb[s_base + 6u] = xv.w;
                }
                const uint2 w0_cur = pW0[sub * 4u];
                const uint2 w1_cur = pW1[sub * 4u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.x);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.x);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.y);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.y);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][32u + fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
            }
            pW0 += 512u;
            pW1 += 512u;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                acc0[s] = fma(sum256[s], so0.y, fma(fma(-128.0f, sum256[s], dot0[s]), so0.x, acc0[s]));
                acc1[s] = fma(sum256[s], so1.y, fma(fma(-128.0f, sum256[s], dot1[s]), so1.x, acc1[s]));
            }
        } else {
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint buf = sub & 1u;
                const uint k4_off = (g << 6) + (sub << 4) + c4_loc;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint gm = m0 + s * 8u + r_loc;
                    const bfloat4 xv = (gm < M) ? X4[uint64_t(gm) * k4 + uint64_t(k4_off)] : bfloat4(0.0bf);
                    threadgroup bfloat *sb = reinterpret_cast<threadgroup bfloat *>(sX[buf][s]);
                    sb[s_base + 0u] = xv.x;
                    sb[s_base + 2u] = xv.y;
                    sb[s_base + 4u] = xv.z;
                    sb[s_base + 6u] = xv.w;
                }
                const uint2 w0_cur = pW0[sub * 4u];
                const uint2 w1_cur = pW1[sub * 4u];
                const float2 so0 = float2(pWso0[sub * 32u]);
                const float2 so1 = float2(pWso1[sub * 32u]);
                float2 dot0[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
                float2 dot1[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.x);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.x);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
                {
                    const uint4 q0 = quant_nibble_pairs(w0_cur.y);
                    const bfloat2 a0 = unpack_pair_bf(q0.x), a1 = unpack_pair_bf(q0.y), a2 = unpack_pair_bf(q0.z), a3 = unpack_pair_bf(q0.w);
                    const uint4 q1 = quant_nibble_pairs(w1_cur.y);
                    const bfloat2 d0 = unpack_pair_bf(q1.x), d1 = unpack_pair_bf(q1.y), d2 = unpack_pair_bf(q1.z), d3 = unpack_pair_bf(q1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][32u + fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot0[s], a3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot1[s], d3, b[3]);
                    }
                }
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint r0 = m0 + s * 8u + fn;
                    const uint r1 = r0 + 1u;
                    const float2 sum64 = float2(
                        (r0 < M) ? x_sum[uint64_t(r0) * uint64_t(G_sum) + uint64_t(g * 4u + sub)] : 0.0f,
                        (r1 < M) ? x_sum[uint64_t(r1) * uint64_t(G_sum) + uint64_t(g * 4u + sub)] : 0.0f);
                    acc0[s] = fma(sum64, so0.y, fma(fma(-128.0f, sum64, dot0[s]), so0.x, acc0[s]));
                    acc1[s] = fma(sum64, so1.y, fma(fma(-128.0f, sum64, dot1[s]), so1.x, acc1[s]));
                }
            }
            pW0 += 512u; pW1 += 512u;
            pWso0 += 128u; pWso1 += 128u;
        }
    }

    device float *Y = (pi == 0u) ? Y0 : (pi == 1u) ? Y1 : (pi == 2u) ? Y2 : Y3;
    if (col0 < N) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r0 = m0 + s * 8u + fn;
            const uint r1 = r0 + 1u;
            if (r0 < M) Y[uint64_t(r0) * uint64_t(N) + uint64_t(col0)] = acc0[s].x;
            if (r1 < M) Y[uint64_t(r1) * uint64_t(N) + uint64_t(col0)] = acc0[s].y;
        }
    }
    if (has1 && col1 < N) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r0 = m0 + s * 8u + fn;
            const uint r1 = r0 + 1u;
            if (r0 < M) Y[uint64_t(r0) * uint64_t(N) + uint64_t(col1)] = acc1[s].x;
            if (r1 < M) Y[uint64_t(r1) * uint64_t(N) + uint64_t(col1)] = acc1[s].y;
        }
    }
}

template [[host_name("mg_q4_multi_pf_m32")]]
kernel void mg_q4_multi_pf_m32_impl<0u>(
    device const bfloat *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, constant MGParams &, uint2, uint, uint, uint);

template [[host_name("mg_q4_gs64_multi_pf_m32")]]
kernel void mg_q4_multi_pf_m32_impl<1u>(
    device const bfloat *, device const MGLinearDesc *,
    device float *, device float *, device float *, device float *,
    device const float *, constant MGParams &, uint2, uint, uint, uint);

template <uint IS_GS64>
kernel void mg_q4_gu_pf_m32_impl(
    device const bfloat       *X_bf16   [[buffer(0)]],
    device const MGLinearDesc *descs    [[buffer(1)]],
    device bfloat             *out_bf16 [[buffer(2)]],
    device const float        *x_sum    [[buffer(3)]],
    constant MGParams         &p        [[buffer(11)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint N = p.u[1];
    const uint K = p.u[2];
    const uint desc_base = p.u[3];
    const uint nt = gid.x;
    const uint n0 = nt * 32u;
    const uint m0 = gid.y * 32u;
    if (n0 >= N || m0 >= M) return;

    const MGLinearDesc d_g = descs[desc_base];
    const MGLinearDesc d_u = descs[desc_base + 1u];
    const uint G = K >> 8;
    const uint G_sum = IS_GS64 ? (K >> 6) : G;
    const uint64_t k4 = uint64_t(K >> 2);
    device const bfloat4 *X4 = reinterpret_cast<device const bfloat4 *>(X_bf16);

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm, fn = l.fn, c = fn >> 1;
    const uint nr = sg * 8u + fm;
    const uint col = n0 + nr;

    const uint64_t tidx0 = uint64_t(nt) * uint64_t(G);
    const uint64_t off0 = tidx0 * 512ull + uint64_t(nr) * 16ull + uint64_t(c);
    const uint64_t woff0 = tidx0 * (IS_GS64 ? 128ull : 32ull) + uint64_t(nr);
    device const uint2 *pWg = reinterpret_cast<device const uint2 *>(d_g.wp) + off0;
    device const uint2 *pWu = reinterpret_cast<device const uint2 *>(d_u.wp) + off0;
    device const half2 *pWsoG = d_g.wso + woff0;
    device const half2 *pWsoU = d_u.wso + woff0;

    const uint r_loc = tid >> 4;
    const uint c4_loc = tid & 15u;
    const uint col_loc = c4_loc << 2;
    const uint s_vec = (((col_loc >> 3) & 1u) << 5) | (((col_loc >> 4) & 3u) << 3) | (((col_loc >> 2) & 1u) << 2) | (r_loc >> 1);
    const uint s_base = (s_vec << 3) | (r_loc & 1u);

    threadgroup vec<bfloat, 8> sX[2][4][64];
    float2 acc_g[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    float2 acc_u[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };

    for (uint g = 0u; g < G; ++g) {
        if (IS_GS64 == 0u) {
            float2 sum256[4];
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint r0 = m0 + s * 8u + fn;
                const uint r1 = r0 + 1u;
                sum256[s] = float2(
                    (r0 < M) ? x_sum[uint64_t(r0) * uint64_t(G_sum) + uint64_t(g)] : 0.0f,
                    (r1 < M) ? x_sum[uint64_t(r1) * uint64_t(G_sum) + uint64_t(g)] : 0.0f);
            }
            const float2 so_g = float2(*pWsoG); pWsoG += 32u;
            const float2 so_u = float2(*pWsoU); pWsoU += 32u;
            float2 dot_g[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
            float2 dot_u[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint buf = sub & 1u;
                const uint k4_off = (g << 6) + (sub << 4) + c4_loc;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint gm = m0 + s * 8u + r_loc;
                    const bfloat4 xv = (gm < M) ? X4[uint64_t(gm) * k4 + uint64_t(k4_off)] : bfloat4(0.0bf);
                    threadgroup bfloat *sb = reinterpret_cast<threadgroup bfloat *>(sX[buf][s]);
                    sb[s_base + 0u] = xv.x;
                    sb[s_base + 2u] = xv.y;
                    sb[s_base + 4u] = xv.z;
                    sb[s_base + 6u] = xv.w;
                }
                const uint2 wg_cur = pWg[sub * 4u];
                const uint2 wu_cur = pWu[sub * 4u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint4 pg0 = quant_nibble_pairs(wg_cur.x);
                    const bfloat2 g0 = unpack_pair_bf(pg0.x), g1 = unpack_pair_bf(pg0.y), g2 = unpack_pair_bf(pg0.z), g3 = unpack_pair_bf(pg0.w);
                    const uint4 pu0 = quant_nibble_pairs(wu_cur.x);
                    const bfloat2 u0 = unpack_pair_bf(pu0.x), u1 = unpack_pair_bf(pu0.y), u2 = unpack_pair_bf(pu0.z), u3 = unpack_pair_bf(pu0.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u3, b[3]);
                    }
                }
                {
                    const uint4 pg1 = quant_nibble_pairs(wg_cur.y);
                    const bfloat2 g0 = unpack_pair_bf(pg1.x), g1 = unpack_pair_bf(pg1.y), g2 = unpack_pair_bf(pg1.z), g3 = unpack_pair_bf(pg1.w);
                    const uint4 pu1 = quant_nibble_pairs(wu_cur.y);
                    const bfloat2 u0 = unpack_pair_bf(pu1.x), u1 = unpack_pair_bf(pu1.y), u2 = unpack_pair_bf(pu1.z), u3 = unpack_pair_bf(pu1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][32u + fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u3, b[3]);
                    }
                }
            }
            pWg += 512u;
            pWu += 512u;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                acc_g[s] = fma(sum256[s], so_g.y, fma(fma(-128.0f, sum256[s], dot_g[s]), so_g.x, acc_g[s]));
                acc_u[s] = fma(sum256[s], so_u.y, fma(fma(-128.0f, sum256[s], dot_u[s]), so_u.x, acc_u[s]));
            }
        } else {
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint buf = sub & 1u;
                const uint k4_off = (g << 6) + (sub << 4) + c4_loc;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint gm = m0 + s * 8u + r_loc;
                    const bfloat4 xv = (gm < M) ? X4[uint64_t(gm) * k4 + uint64_t(k4_off)] : bfloat4(0.0bf);
                    threadgroup bfloat *sb = reinterpret_cast<threadgroup bfloat *>(sX[buf][s]);
                    sb[s_base + 0u] = xv.x;
                    sb[s_base + 2u] = xv.y;
                    sb[s_base + 4u] = xv.z;
                    sb[s_base + 6u] = xv.w;
                }
                const uint2 wg_cur = pWg[sub * 4u];
                const uint2 wu_cur = pWu[sub * 4u];
                const float2 so_g = float2(pWsoG[sub * 32u]);
                const float2 so_u = float2(pWsoU[sub * 32u]);
                float2 dot_g[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
                float2 dot_u[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint4 pg0 = quant_nibble_pairs(wg_cur.x);
                    const bfloat2 g0 = unpack_pair_bf(pg0.x), g1 = unpack_pair_bf(pg0.y), g2 = unpack_pair_bf(pg0.z), g3 = unpack_pair_bf(pg0.w);
                    const uint4 pu0 = quant_nibble_pairs(wu_cur.x);
                    const bfloat2 u0 = unpack_pair_bf(pu0.x), u1 = unpack_pair_bf(pu0.y), u2 = unpack_pair_bf(pu0.z), u3 = unpack_pair_bf(pu0.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u3, b[3]);
                    }
                }
                {
                    const uint4 pg1 = quant_nibble_pairs(wg_cur.y);
                    const bfloat2 g0 = unpack_pair_bf(pg1.x), g1 = unpack_pair_bf(pg1.y), g2 = unpack_pair_bf(pg1.z), g3 = unpack_pair_bf(pg1.w);
                    const uint4 pu1 = quant_nibble_pairs(wu_cur.y);
                    const bfloat2 u0 = unpack_pair_bf(pu1.x), u1 = unpack_pair_bf(pu1.y), u2 = unpack_pair_bf(pu1.z), u3 = unpack_pair_bf(pu1.w);
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const vec<bfloat, 8> bq = sX[buf][s][32u + fm * 4u + c];
                        thread const bfloat2 *b = reinterpret_cast<thread const bfloat2 *>(&bq);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_g[s], g3, b[3]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u0, b[0]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u1, b[1]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u2, b[2]);
                        sgmatrix::mma_acc<bfloat>(dot_u[s], u3, b[3]);
                    }
                }
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    const uint r0 = m0 + s * 8u + fn;
                    const uint r1 = r0 + 1u;
                    const float2 sum64 = float2(
                        (r0 < M) ? x_sum[uint64_t(r0) * uint64_t(G_sum) + uint64_t(g * 4u + sub)] : 0.0f,
                        (r1 < M) ? x_sum[uint64_t(r1) * uint64_t(G_sum) + uint64_t(g * 4u + sub)] : 0.0f);
                    acc_g[s] = fma(sum64, so_g.y, fma(fma(-128.0f, sum64, dot_g[s]), so_g.x, acc_g[s]));
                    acc_u[s] = fma(sum64, so_u.y, fma(fma(-128.0f, sum64, dot_u[s]), so_u.x, acc_u[s]));
                }
            }
            pWg += 512u; pWu += 512u;
            pWsoG += 128u; pWsoU += 128u;
        }
    }

    const float l2e = 1.4426950408889634f;
    if (col < N) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r0 = m0 + s * 8u + fn;
            const uint r1 = r0 + 1u;
            if (r0 < M) {
                const float g = acc_g[s].x;
                out_bf16[uint64_t(r0) * uint64_t(N) + uint64_t(col)] = bfloat((g / (1.0f + exp2(-g * l2e))) * acc_u[s].x);
            }
            if (r1 < M) {
                const float g = acc_g[s].y;
                out_bf16[uint64_t(r1) * uint64_t(N) + uint64_t(col)] = bfloat((g / (1.0f + exp2(-g * l2e))) * acc_u[s].y);
            }
        }
    }
}

template [[host_name("mg_q4_gu_pf_m32")]]
kernel void mg_q4_gu_pf_m32_impl<0u>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2, uint, uint, uint);

template [[host_name("mg_q4_gs64_gu_pf_m32")]]
kernel void mg_q4_gu_pf_m32_impl<1u>(
    device const bfloat *, device const MGLinearDesc *, device bfloat *, device const float *,
    constant MGParams &, uint2, uint, uint, uint);

kernel void mg_gather_rows_f32(
    device const float *src     [[buffer(0)]],
    device float       *dst     [[buffer(1)]],
    device const uint  *row_map [[buffer(2)]],
    constant MGParams  &p       [[buffer(11)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    const uint elems4 = p.u[0] >> 2;
    const uint T = p.u[1];
    const uint col4 = gid.x * 256u + tid;
    const uint t = gid.y;
    if (t >= T || col4 >= elems4) return;
    const uint src_row = row_map[t];
    ((device float4 *)dst)[uint64_t(t) * uint64_t(elems4) + uint64_t(col4)] =
        ((device const float4 *)src)[uint64_t(src_row) * uint64_t(elems4) + uint64_t(col4)];
}

kernel void mg_qk_norm_rope_kv_batch(
    device float          *Q        [[buffer(0)]],
    device const float    *K_in     [[buffer(1)]],
    device const float    *V_in     [[buffer(2)]],
    device const MGKvDesc *kv_descs [[buffer(3)]],
    constant MGParams     &p        [[buffer(11)]],
    constant uint         *slot_pos [[buffer(12)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    const uint nAct = p.u[0];
    const uint nL = p.u[1];
    const uint li = p.u[2];
    const uint is_sliding = p.u[3];
    const float eps = as_type<float>(p.u[4]);
    const float q_scale = as_type<float>(p.u[5]);
    const float theta = as_type<float>(p.u[6]);

    const uint pair_id = gid.x;
    const uint k = gid.y;
    if (pair_id >= 17u || k >= nAct) return;
    const uint d0 = simd_lane;
    const uint d1 = simd_lane + 32u;
    const uint slot_id = slot_pos[k * 2u];
    const uint pos = slot_pos[k * 2u + 1u];

    float cs0 = 1.0f, sn0 = 0.0f, cs1 = 1.0f, sn1 = 0.0f;
    if (is_sliding != 0u) {
        const float neg_log2_t = -log2(theta) * (1.0f / 64.0f);
        const float fpos = float(pos);
        sn0 = sincos(fpos * exp2(neg_log2_t * float(d0)), cs0);
        sn1 = sincos(fpos * exp2(neg_log2_t * float(d1)), cs1);
    }

    if (pair_id < 16u) {
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint hid = (pair_id << 1) + sub;
            const uint64_t qoff = uint64_t(k) * 4096u + uint64_t(hid) * 128u;
            float a0 = Q[qoff + d0];
            float b0 = Q[qoff + d0 + 64u];
            float a1 = Q[qoff + d1];
            float b1 = Q[qoff + d1 + 64u];

            const float sq = simd_sum(fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps) * q_scale;
            a0 *= inv; b0 *= inv;
            a1 *= inv; b1 *= inv;

            if (is_sliding != 0u) {
                const float na0 = a0 * cs0 - b0 * sn0;
                const float nb0 = b0 * cs0 + a0 * sn0;
                const float na1 = a1 * cs1 - b1 * sn1;
                const float nb1 = b1 * cs1 + a1 * sn1;
                a0 = na0; b0 = nb0;
                a1 = na1; b1 = nb1;
            }
            Q[qoff + d0] = a0;
            Q[qoff + d0 + 64u] = b0;
            Q[qoff + d1] = a1;
            Q[qoff + d1 + 64u] = b1;
        }
    } else {
        const MGKvDesc kd = kv_descs[uint64_t(slot_id) * uint64_t(nL) + uint64_t(li)];
        const uint kv_slot = (is_sliding != 0u) ? (pos & 4095u) : pos;
        for (uint kvh = 0u; kvh < 2u; ++kvh) {
            const uint64_t koff = uint64_t(k) * 256u + uint64_t(kvh) * 128u;
            float a0 = K_in[koff + d0];
            float b0 = K_in[koff + d0 + 64u];
            float a1 = K_in[koff + d1];
            float b1 = K_in[koff + d1 + 64u];

            const float sq = simd_sum(fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1))));
            const float inv = rsqrt(sq * (1.0f / 128.0f) + eps);
            a0 *= inv; b0 *= inv;
            a1 *= inv; b1 *= inv;

            if (is_sliding != 0u) {
                const float na0 = a0 * cs0 - b0 * sn0;
                const float nb0 = b0 * cs0 + a0 * sn0;
                const float na1 = a1 * cs1 - b1 * sn1;
                const float nb1 = b1 * cs1 + a1 * sn1;
                a0 = na0; b0 = nb0;
                a1 = na1; b1 = nb1;
            }
            if (kd.pad != 0u) {
                const uint64_t q4_off = (uint64_t(kv_slot) * 2ull + uint64_t(kvh)) * 80ull;
                mg_kv_q4_store_head(reinterpret_cast<device uchar *>(kd.kc) + q4_off,
                                    a0, a1, b0, b1, simd_lane);
                mg_kv_q4_store_head(reinterpret_cast<device uchar *>(kd.vc) + q4_off,
                                    V_in[koff + d0], V_in[koff + d1],
                                    V_in[koff + d0 + 64u], V_in[koff + d1 + 64u], simd_lane);
            } else {
                const uint64_t dst_off = uint64_t(kv_slot) * 256u + uint64_t(kvh) * 128u;
                kd.kc[dst_off + d0] = bfloat(a0);
                kd.kc[dst_off + d0 + 64u] = bfloat(b0);
                kd.kc[dst_off + d1] = bfloat(a1);
                kd.kc[dst_off + d1 + 64u] = bfloat(b1);
                kd.vc[dst_off + d0] = bfloat(V_in[koff + d0]);
                kd.vc[dst_off + d0 + 64u] = bfloat(V_in[koff + d0 + 64u]);
                kd.vc[dst_off + d1] = bfloat(V_in[koff + d1]);
                kd.vc[dst_off + d1 + 64u] = bfloat(V_in[koff + d1 + 64u]);
            }
        }
    }
}

kernel void cand_attn_m1_batch_sal(
    device const float            *Q        [[buffer(0)]],
    device const MGKvDesc         *kv_descs [[buffer(1)]],
    device const float            *Gate     [[buffer(2)]],
    device bfloat                 *Out_bf16 [[buffer(3)]],
    device float                  *x_sum    [[buffer(4)]],
    device coherent(device) float *PartO    [[buffer(5)]],
    device coherent(device) float *PartML   [[buffer(6)]],
    device atomic_uint            *locks    [[buffer(7)]],
    device bfloat                 *x_t16    [[buffer(8)]],
    constant MGParams             &p        [[buffer(11)]],
    constant uint                 *slot_pos [[buffer(12)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint nAct = p.u[0];
    const uint nL = p.u[1];
    const uint li = p.u[2];
    const uint is_sliding = p.u[3];
    const uint num_splits = p.u[4];
    const uint t16_tot = p.u[5];
    const uint skip_ob = p.u[6];
    const uint kvh = gid.x;
    const uint k = gid.y;
    const uint sp = gid.z;
    if (kvh >= 2u || k >= nAct || sp >= num_splits) return;

    const uint slot_id = slot_pos[k * 2u];
    const uint base_pos = slot_pos[k * 2u + 1u];
    const MGKvDesc kd = kv_descs[uint64_t(slot_id) * uint64_t(nL) + uint64_t(li)];

    const uint q_loc = tid >> 3;
    const uint d_grp = tid & 7u;
    const uint qh = kvh * 16u + q_loc;

    const uint start_p = (is_sliding != 0u && base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
    const uint total_keys = base_pos - start_p + 1u;
    const uint chunk = (total_keys + num_splits - 1u) / num_splits;
    const uint k_beg = min(sp * chunk, total_keys);
    const uint k_end = min(k_beg + chunk, total_keys);

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    device const float4 *Q4 = (device const float4 *)Q + uint64_t(k) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float4 qv[4];
    float4 ac[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { qv[i] = Q4[i] * scale_log2; ac[i] = float4(0.0f); }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    threadgroup bfloat4 sK[16][32];
    threadgroup bfloat4 sV[16][32];
    device const bfloat4 *K4 = (device const bfloat4 *)kd.kc;
    device const bfloat4 *V4 = (device const bfloat4 *)kd.vc;
    device const uchar *Kb = reinterpret_cast<device const uchar *>(kd.kc);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(kd.vc);
    const uint is_q4 = kd.pad;
    const uint ld_k0 = tid >> 5;
    const uint ld_l  = tid & 31u;

    for (uint step_blk = k_beg; step_blk < k_end; step_blk += 16u) {
        const uint blk_len = min(16u, k_end - step_blk);
        if (is_q4 == 0u) {
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = start_p + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    const uint64_t off4 = (uint64_t(slot) * 256u + uint64_t(kvh) * 128u) >> 2;
                    sK[b][ld_l] = K4[off4 + ld_l];
                    sV[b][ld_l] = V4[off4 + ld_l];
                }
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 16u; u += 4u) {
                const uint b = u + ld_k0;
                if (b < blk_len) {
                    const uint kp = start_p + step_blk + b;
                    const uint slot = (is_sliding != 0u) ? (kp & 4095u) : kp;
                    sK[b][ld_l] = bfloat4(mg_kv_deq4_f4(Kb, slot, kvh, ld_l));
                    sV[b][ld_l] = bfloat4(mg_kv_deq4_f4(Vb, slot, kvh, ld_l));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[16];
        float mx = m_i;
        for (uint b = 0u; b < blk_len; ++b) {
            float dotp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dotp += dot(qv[i], float4(sK[b][d_grp * 4u + uint(i)]));
            const float s = simd8_sum(dotp);
            sc[b] = s;
            mx = max(mx, s);
        }
        const float a = (m_i == -INFINITY) ? 0.0f : exp2(m_i - mx);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ac[i] *= a;
        l_i *= a;
        m_i = mx;
        for (uint b = 0u; b < blk_len; ++b) {
            const float bt = exp2(sc[b] - mx);
            l_i += bt;
            #pragma unroll
            for (int i = 0; i < 4; ++i) ac[i] = fma(float4(sV[b][d_grp * 4u + uint(i)]), bt, ac[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (num_splits > 1u) {
        const uint64_t po_slot = uint64_t(slot_id) * 524288ull;
        const uint64_t sp_base = po_slot + (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 512ull;
        device coherent(device) float4 *Po4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sp_base + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) Po4[i] = ac[i];
        const uint64_t ml_slot = uint64_t(slot_id) * 65536ull;
        if (d_grp == 0u) {
            const uint64_t ml_idx = ml_slot + ((uint64_t(kvh) * uint64_t(num_splits) + uint64_t(sp)) * 16ull + uint64_t(q_loc)) * 2ull;
            PartML[ml_idx] = m_i;
            PartML[ml_idx + 1ull] = l_i;
        }
        threadgroup_barrier(mem_flags::mem_device);

        const uint lock_idx = slot_id * 16u + kvh;
        threadgroup uint tg_is_last[1];
        if (tid == 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const uint prev = atomic_fetch_add_explicit(&locks[lock_idx], 1u, memory_order_relaxed);
            if (prev == num_splits - 1u) {
                atomic_store_explicit(&locks[lock_idx], 0u, memory_order_relaxed);
                tg_is_last[0] = 1u;
            } else {
                tg_is_last[0] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_is_last[0] == 0u) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        float m_max = -INFINITY;
        for (uint s = 0u; s < num_splits; ++s) {
            const uint64_t ml_idx = ml_slot + ((uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc)) * 2ull;
            if (PartML[ml_idx + 1ull] > 0.0f) m_max = max(m_max, PartML[ml_idx]);
        }
        float4 os[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        float l_sum = 0.0f;
        {
            #pragma clang fp reassociate(off)
            for (uint s = 0u; s < num_splits; ++s) {
                const uint64_t ml_idx = ml_slot + ((uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 16ull + uint64_t(q_loc)) * 2ull;
                const float lv = PartML[ml_idx + 1ull];
                if (lv > 0.0f) {
                    const float w = exp2(PartML[ml_idx] - m_max);
                    const uint64_t sb = po_slot + (uint64_t(kvh) * uint64_t(num_splits) + uint64_t(s)) * 512ull + uint64_t(q_loc) * 32ull + uint64_t(d_grp * 4u);
                    device coherent(device) float4 *Ps4 = reinterpret_cast<device coherent(device) float4 *>(PartO) + sb;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) os[i] = os[i] + Ps4[i] * w;
                    l_sum = l_sum + lv * w;
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) ac[i] = os[i];
        l_i = l_sum;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const float l2e = 1.4426950408889634f;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    device const float4 *G4 = (device const float4 *)Gate + uint64_t(k) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    device bfloat4 *O4 = (device bfloat4 *)Out_bf16 + uint64_t(k) * 1024ull + uint64_t(qh) * 32ull + uint64_t(d_grp * 4u);
    float part_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bfloat4 ob = bfloat4((ac[i] * inv_l) / (1.0f + exp2(-G4[i] * l2e)));
        if (skip_ob == 0u) O4[i] = ob;
        if (t16_tot >= 2u && t16_tot <= 16u) {
            const uint col = qh * 128u + (d_grp * 4u + uint(i)) * 4u;
            t16_k64_store_bf4_m16(x_t16, k, col, 4096u, ob);
            if (k == 0u && t16_tot < padM) {
                for (uint zr = t16_tot; zr < padM; ++zr) t16_k64_store_bf4_m16(x_t16, zr, col, 4096u, bfloat4(0.0bf));
            }
        }
        part_s += (float(ob.x) + float(ob.y)) + (float(ob.z) + float(ob.w));
    }
    const float g256 = simd16_sum(part_s);
    if ((tid & 15u) == 0u) {
        const uint grp = kvh * 8u + (tid >> 4);
        x_sum[uint64_t(k) * 16ull + uint64_t(grp)] = g256;
        if (t16_tot >= 2u && t16_tot <= 16u && k == 0u && t16_tot < padM) {
            for (uint zr = t16_tot; zr < padM; ++zr) x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
        }
    }
}

kernel void cand_attn_8row_mma_1pass(
    device const float  *Q        [[buffer(0)]],
    device const bfloat *K_cache  [[buffer(1)]],
    device const bfloat *V_cache  [[buffer(2)]],
    device const uint   *pos_buf  [[buffer(3)]],
    device const uint   *tree_msk [[buffer(4)]],
    device const float  *Gate     [[buffer(5)]],
    device float        *x_sum    [[buffer(6)]],
    device bfloat       *x_t16    [[buffer(7)]],
    constant MGParams   &p        [[buffer(11)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint M = p.u[0];
    const uint base_pos = p.u[1];
    const uint is_sliding = p.u[2];
    const uint use_tree_mask = p.u[5];
    const uint use_pos_buf = p.u[6];
    const uint t16_tot = p.u[7];
    const uint t16_row_base = p.u[8];
    const uint row_major_out = p.u[9];
    const uint is_q4 = p.u[10];

    const uint grp = gid.x;
    const uint m_base = gid.y * 8u;
    if (grp >= 16u || m_base >= M) return;
    const uint m_cnt = min(8u, M - m_base);
    const uint kvh = grp >> 3;
    const uint qh = grp * 2u + sg;

    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint gm = m_base + min(fm, m_cnt - 1u);
    const bool row_ok = (fm < m_cnt);

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    simdgroup_matrix<half, 8, 8> qm[16];
    simdgroup_matrix<float, 8, 8> om[16];
    device const float *Qr = Q + uint64_t(gm) * 4096ull + uint64_t(qh) * 128ull;
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) {
        const uint col = d * 8u + fn;
        sgmatrix::te(qm[d]) = half2(half(Qr[col] * scale_log2), half(Qr[col + 1u] * scale_log2));
        sgmatrix::te(om[d]) = float2(0.0f);
    }

    const uint my_pos = (use_pos_buf != 0u) ? mg_untag_pos(pos_buf[gm]) : (base_pos + gm);
    const uint my_st = (is_sliding != 0u && my_pos >= 2047u) ? (my_pos - 2047u) : 0u;
    const uint my_msk = (use_tree_mask != 0u) ? tree_msk[gm] : 0u;
    const uint min_start = simd_min(row_ok ? my_st : 0xFFFFFFFFu);
    const uint max_pos = simd_max(row_ok ? my_pos : 0u);

    threadgroup half sK[16][128];
    threadgroup half sV[16][128];
    device const bfloat4 *K4 = (device const bfloat4 *)K_cache;
    device const bfloat4 *V4 = (device const bfloat4 *)V_cache;
    device const uchar *Kb = reinterpret_cast<device const uchar *>(K_cache);
    device const uchar *Vb = reinterpret_cast<device const uchar *>(V_cache);
    const uint ld_r0 = tid >> 5;
    const uint ld_c = tid & 31u;

    float m_row = -INFINITY;
    float l_row = 0.0f;

    const uint pref_end = (use_tree_mask != 0u) ? base_pos : (max_pos + 1u);
    for (uint kp_blk = min_start; kp_blk < pref_end; kp_blk += 16u) {
        const uint blk_len = min(16u, pref_end - kp_blk);
        #pragma unroll
        for (uint u = 0u; u < 16u; u += 2u) {
            const uint b = u + ld_r0;
            if (b < blk_len) {
                const uint kp = kp_blk + b;
                const uint sl = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(sl) * 256u + uint64_t(kvh) * 128u) >> 2;
                ((threadgroup half4 *)&sK[b][0])[ld_c] = (is_q4 != 0u) ? half4(mg_kv_deq4_f4(Kb, sl, kvh, ld_c)) : half4(float4(K4[off4 + ld_c]));
                ((threadgroup half4 *)&sV[b][0])[ld_c] = (is_q4 != 0u) ? half4(mg_kv_deq4_f4(Vb, sl, kvh, ld_c)) : half4(float4(V4[off4 + ld_c]));
            } else {
                ((threadgroup half4 *)&sK[b][0])[ld_c] = half4(0.0h);
                ((threadgroup half4 *)&sV[b][0])[ld_c] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sm0, sm1;
        sgmatrix::te(sm0) = float2(0.0f);
        sgmatrix::te(sm1) = float2(0.0f);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_matrix<half, 8, 8> km0;
            simdgroup_load(km0, &sK[0][d * 8u], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sm0, qm[d], km0, sm0);
            if (blk_len > 8u) {
                simdgroup_matrix<half, 8, 8> km1;
                simdgroup_load(km1, &sK[8][d * 8u], 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sm1, qm[d], km1, sm1);
            }
        }

        float2 s0 = sgmatrix::te(sm0);
        float2 s1 = (blk_len > 8u) ? sgmatrix::te(sm1) : float2(-INFINITY);
        const uint k0 = kp_blk + fn;
        const uint k1 = k0 + 1u;
        const uint k2 = kp_blk + fn + 8u;
        const uint k3 = k2 + 1u;
        const uint hi = (use_tree_mask != 0u) ? (base_pos - 1u) : my_pos;
        if (fn >= blk_len || k0 < my_st || k0 > hi) s0.x = -INFINITY;
        if (fn + 1u >= blk_len || k1 < my_st || k1 > hi) s0.y = -INFINITY;
        if (fn + 8u >= blk_len || k2 < my_st || k2 > hi) s1.x = -INFINITY;
        if (fn + 9u >= blk_len || k3 < my_st || k3 > hi) s1.y = -INFINITY;

        float rmx = max(max(s0.x, s0.y), max(s1.x, s1.y));
        rmx = max(rmx, simd_shuffle_xor(rmx, 1u));
        rmx = max(rmx, simd_shuffle_xor(rmx, 8u));
        const float new_m = max(m_row, rmx);
        const float alpha = (m_row == -INFINITY || new_m == -INFINITY) ? 0.0f : exp2(m_row - new_m);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) sgmatrix::te(om[d]) *= alpha;
        l_row *= alpha;
        m_row = new_m;

        const float2 p0f = float2((s0.x == -INFINITY) ? 0.0f : exp2(s0.x - new_m),
                                  (s0.y == -INFINITY) ? 0.0f : exp2(s0.y - new_m));
        const float2 p1f = float2((s1.x == -INFINITY) ? 0.0f : exp2(s1.x - new_m),
                                  (s1.y == -INFINITY) ? 0.0f : exp2(s1.y - new_m));
        float rsum = (p0f.x + p0f.y) + (p1f.x + p1f.y);
        rsum += simd_shuffle_xor(rsum, 1u);
        rsum += simd_shuffle_xor(rsum, 8u);
        l_row += rsum;

        simdgroup_matrix<half, 8, 8> pm0, pm1;
        sgmatrix::te(pm0) = half2(p0f);
        sgmatrix::te(pm1) = half2(p1f);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_matrix<half, 8, 8> vm0;
            simdgroup_load(vm0, &sV[0][d * 8u], 128u, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(om[d], pm0, vm0, om[d]);
            if (blk_len > 8u) {
                simdgroup_matrix<half, 8, 8> vm1;
                simdgroup_load(vm1, &sV[8][d * 8u], 128u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(om[d], pm1, vm1, om[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (use_tree_mask != 0u) {
        const uint blk_len = M;
        #pragma unroll
        for (uint u = 0u; u < 16u; u += 2u) {
            const uint b = u + ld_r0;
            if (b < blk_len) {
                const uint kp = base_pos + b;
                const uint sl = (is_sliding != 0u) ? (kp & 4095u) : kp;
                const uint64_t off4 = (uint64_t(sl) * 256u + uint64_t(kvh) * 128u) >> 2;
                ((threadgroup half4 *)&sK[b][0])[ld_c] = (is_q4 != 0u) ? half4(mg_kv_deq4_f4(Kb, sl, kvh, ld_c)) : half4(float4(K4[off4 + ld_c]));
                ((threadgroup half4 *)&sV[b][0])[ld_c] = (is_q4 != 0u) ? half4(mg_kv_deq4_f4(Vb, sl, kvh, ld_c)) : half4(float4(V4[off4 + ld_c]));
            } else {
                ((threadgroup half4 *)&sK[b][0])[ld_c] = half4(0.0h);
                ((threadgroup half4 *)&sV[b][0])[ld_c] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sm0, sm1;
        sgmatrix::te(sm0) = float2(0.0f);
        sgmatrix::te(sm1) = float2(0.0f);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_matrix<half, 8, 8> km0;
            simdgroup_load(km0, &sK[0][d * 8u], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sm0, qm[d], km0, sm0);
            if (blk_len > 8u) {
                simdgroup_matrix<half, 8, 8> km1;
                simdgroup_load(km1, &sK[8][d * 8u], 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sm1, qm[d], km1, sm1);
            }
        }

        float2 s0 = sgmatrix::te(sm0);
        float2 s1 = (blk_len > 8u) ? sgmatrix::te(sm1) : float2(-INFINITY);
        if (fn >= blk_len || ((my_msk >> fn) & 1u) == 0u) s0.x = -INFINITY;
        if (fn + 1u >= blk_len || ((my_msk >> (fn + 1u)) & 1u) == 0u) s0.y = -INFINITY;
        if (fn + 8u >= blk_len || ((my_msk >> (fn + 8u)) & 1u) == 0u) s1.x = -INFINITY;
        if (fn + 9u >= blk_len || ((my_msk >> (fn + 9u)) & 1u) == 0u) s1.y = -INFINITY;

        float rmx = max(max(s0.x, s0.y), max(s1.x, s1.y));
        rmx = max(rmx, simd_shuffle_xor(rmx, 1u));
        rmx = max(rmx, simd_shuffle_xor(rmx, 8u));
        const float new_m = max(m_row, rmx);
        const float alpha = (m_row == -INFINITY || new_m == -INFINITY) ? 0.0f : exp2(m_row - new_m);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) sgmatrix::te(om[d]) *= alpha;
        l_row *= alpha;
        m_row = new_m;

        const float2 p0f = float2((s0.x == -INFINITY) ? 0.0f : exp2(s0.x - new_m),
                                  (s0.y == -INFINITY) ? 0.0f : exp2(s0.y - new_m));
        const float2 p1f = float2((s1.x == -INFINITY) ? 0.0f : exp2(s1.x - new_m),
                                  (s1.y == -INFINITY) ? 0.0f : exp2(s1.y - new_m));
        float rsum = (p0f.x + p0f.y) + (p1f.x + p1f.y);
        rsum += simd_shuffle_xor(rsum, 1u);
        rsum += simd_shuffle_xor(rsum, 8u);
        l_row += rsum;

        simdgroup_matrix<half, 8, 8> pm0, pm1;
        sgmatrix::te(pm0) = half2(p0f);
        sgmatrix::te(pm1) = half2(p1f);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_matrix<half, 8, 8> vm0;
            simdgroup_load(vm0, &sV[0][d * 8u], 128u, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(om[d], pm0, vm0, om[d]);
            if (blk_len > 8u) {
                simdgroup_matrix<half, 8, 8> vm1;
                simdgroup_load(vm1, &sV[8][d * 8u], 128u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(om[d], pm1, vm1, om[d]);
            }
        }
    }

    const float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    const float l2e = 1.4426950408889634f;
    const uint padM = (t16_tot <= 8u) ? 8u : 16u;
    const bool do_zero = (t16_row_base == 0u && gid.y == 0u && t16_tot >= 2u && t16_tot < padM);

    float part_s = 0.0f;
    if (row_ok) {
        device const float *Gr = Gate + uint64_t(gm) * 4096ull + uint64_t(qh) * 128ull;
        const uint dst_row = t16_row_base + gm;
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            const float2 ov = sgmatrix::te(om[d]) * inv_l;
            const uint c0 = d * 8u + fn;
            const bfloat b0 = bfloat(ov.x / (1.0f + exp2(-Gr[c0] * l2e)));
            const bfloat b1 = bfloat(ov.y / (1.0f + exp2(-Gr[c0 + 1u] * l2e)));
            const uint col = qh * 128u + c0;
            if (row_major_out != 0u) {
                const uint64_t rmo = uint64_t(dst_row) * 4096ull + uint64_t(col);
                x_t16[rmo] = b0;
                x_t16[rmo + 1ull] = b1;
            } else if (t16_tot >= 2u && t16_tot <= 16u) {
                x_t16[t16_k64_flat_idx_m16(dst_row, col, 4096u)] = b0;
                x_t16[t16_k64_flat_idx_m16(dst_row, col + 1u, 4096u)] = b1;
                if (do_zero && fm == 0u) {
                    for (uint zr = t16_tot; zr < padM; ++zr) {
                        x_t16[t16_k64_flat_idx_m16(zr, col, 4096u)] = bfloat(0.0bf);
                        x_t16[t16_k64_flat_idx_m16(zr, col + 1u, 4096u)] = bfloat(0.0bf);
                    }
                }
            }
            part_s += float(b0) + float(b1);
        }
    }
    part_s += simd_shuffle_xor(part_s, 1u);
    part_s += simd_shuffle_xor(part_s, 8u);
    threadgroup float sg_s[2][8];
    if (fn == 0u) sg_s[sg][fm] = part_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < m_cnt) {
        x_sum[uint64_t(m_base + tid) * 16ull + uint64_t(grp)] = sg_s[0][tid] + sg_s[1][tid];
    }
    if (do_zero && tid == 0u) {
        for (uint zr = t16_tot; zr < padM; ++zr) {
            x_sum[uint64_t(zr) * 16ull + uint64_t(grp)] = 0.0f;
        }
    }
}

#endif
