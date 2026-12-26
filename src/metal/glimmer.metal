#include <metal_stdlib>
using namespace metal;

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
    uint pad[3];
};

struct glimmer_embed_params_t {
    uint T;
    uint vocab;
    uint hidden;
    uint group_size;
    uint bits;        /* 0 = dense, 4 = affine4, 8 = affine8 */
    uint scale_dtype; /* 0 = BF16, 1 = F16, 2 = F32 */
    uint pad[2];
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

/* ============================================================================
 * Scalar Converters
 * ============================================================================ */

inline float read_scalar(device const uchar *buf, ulong idx, uint dtype)
{
    if (dtype == 0u) {
        ushort u = reinterpret_cast<device const ushort *>(buf)[idx];
        return as_type<float>(uint(u) << 16);
    } else if (dtype == 1u) {
        return float(reinterpret_cast<device const half *>(buf)[idx]);
    } else {
        return reinterpret_cast<device const float *>(buf)[idx];
    }
}

/* ============================================================================
 * MLX Affine 4-bit & 8-bit Matvec / Matmul
 * ============================================================================ */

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
    device const uint *w_row = W + ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc = 0.0f;
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 3;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = w_row[pc];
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
    device const uint *w_row = W + ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 3;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = w_row[pc];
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
    device const uint *w_row = W + ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc = 0.0f;
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 2;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = w_row[pc];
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
    device const uint *w_row = W + ulong(row) * packed_cols;
    ulong g_base = ulong(row) * n_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pc = lane; pc < packed_cols; pc += 32u) {
        uint col0 = pc << 2;
        ulong g = g_base + (col0 / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        uint pk = w_row[pc];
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

kernel void glimmer_fq4_matvec_f32(
    device float *y [[buffer(0)]],
    device const uchar *w_packed [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device const half *offsets [[buffer(3)]],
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
    for (uint bc = lane; bc < byte_cols; bc += 32u) {
        uint col0 = bc << 1;
        ulong g = g_base + (col0 / p.group_size);
        float s = float(scales[g]);
        float o = float(offsets[g]);
        uchar b = wp[bc];
        float w0 = (float(b & 0xFu) + o) * s;
        float w1 = (float(b >> 4) + o) * s;
        acc += w0 * x[col0] + w1 * x[col0 + 1u];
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
    device const half *scales [[buffer(2)]],
    device const half *offsets [[buffer(3)]],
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
    for (uint bc = lane; bc < byte_cols; bc += 32u) {
        uint col0 = bc << 1;
        ulong g = g_base + (col0 / p.group_size);
        float s = float(scales[g]);
        float o = float(offsets[g]);
        uchar b = wp[bc];
        float w0 = (float(b & 0xFu) + o) * s;
        float w1 = (float(b >> 4) + o) * s;
        for (uint ti = 0u; ti < tn; ti++) {
            device const float *xp = X + ulong(t0 + ti) * p.K + col0;
            acc[ti] += w0 * xp[0] + w1 * xp[1];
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
        device const uint *wu = reinterpret_cast<device const uint *>(W);
        uint pk = wu[ulong(utid) * packed_cols + (col >> 3)];
        uint q = (pk >> ((col & 7u) * 4u)) & 0xFu;
        ulong g = ulong(utid) * n_groups + (col / p.group_size);
        float s = read_scalar(scales, g, p.scale_dtype);
        float b = read_scalar(biases, g, p.scale_dtype);
        out[out_idx] = float(q) * s + b;
    } else {
        uint packed_cols = p.hidden >> 2;
        uint n_groups = p.hidden / p.group_size;
        device const uint *wu = reinterpret_cast<device const uint *>(W);
        uint pk = wu[ulong(utid) * packed_cols + (col >> 2)];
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
        float wt = p.has_weights ? read_scalar(wbuf, d, 0u) : 1.0f;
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
    float row_max = -INFINITY;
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

        float new_max = max(row_max, dot_qk);
        float alpha = (row_max == -INFINITY) ? 0.0f : exp(row_max - new_max);
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;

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
        sg_max[sg] = row_max;
        sg_sum[sg] = row_sum;
    }
    for (uint r = 0u; r < n_reg; r++) {
        uint d = lane + r * 32u;
        if (d < p.head_dim) sg_out[sg * 256u + d] = o_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -INFINITY;
    for (uint s = 0u; s < 4u; s++) g_max = max(g_max, sg_max[s]);

    float g_sum = 0.0f;
    float scales_s[4];
    for (uint s = 0u; s < 4u; s++) {
        float sc = (sg_max[s] == -INFINITY) ? 0.0f : exp(sg_max[s] - g_max);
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

    float best_v = -INFINITY;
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
    float row_max = -INFINITY;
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

        float new_max = max(row_max, dot_qk);
        float alpha = (row_max == -INFINITY) ? 0.0f : exp(row_max - new_max);
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;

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

        float new_max = max(row_max, dot_qk);
        float alpha = (row_max == -INFINITY) ? 0.0f : exp(row_max - new_max);
        float w = exp(dot_qk - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;

        for (uint i = 0u; i < n_reg; i++) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) o_reg[i] = o_reg[i] * alpha + w * v_ptr[d];
        }
    }

    threadgroup float sg_max[4];
    threadgroup float sg_sum[4];
    threadgroup float sg_out[4 * 256];

    if (lane == 0u) {
        sg_max[sg] = row_max;
        sg_sum[sg] = row_sum;
    }
    for (uint i = 0u; i < n_reg; i++) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) sg_out[sg * 256u + d] = o_reg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_max = -INFINITY;
    for (uint s = 0u; s < 4u; s++) g_max = max(g_max, sg_max[s]);

    float g_sum = 0.0f;
    float scales_s[4];
    for (uint s = 0u; s < 4u; s++) {
        float sc = (sg_max[s] == -INFINITY) ? 0.0f : exp(sg_max[s] - g_max);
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

    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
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
            lv[0] = lv[1] = lv[2] = lv[3] = -INFINITY;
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
            lv[3] = -INFINITY; li[3] = -1;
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
    device const ushort *pred_cb [[buffer(4)]],
    device const ushort *succ_cb [[buffer(5)]],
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
            float pv = as_type<float>(uint(pred_cb[ulong(safe_pred) * p.rank + tid]) << 16);
            float hv = sel_hidden[ulong(r) * p.rank + tid];
            ctx_vec[tid] = pv * hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c_base = sg; c_base < 16u; c_base += 8u) {
            int cid = cand_ids[ulong(r) * 16u + c_base];
            uint safe_c = (cid >= 0 && uint(cid) < p.vocab) ? uint(cid) : 0u;
            float dot_s = 0.0f;
            for (uint d = lane; d < p.rank; d += 32u) {
                float sv = as_type<float>(uint(succ_cb[ulong(safe_c) * p.rank + d]) << 16);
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
