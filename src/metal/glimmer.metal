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
