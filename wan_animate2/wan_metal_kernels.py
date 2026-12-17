import mlx.core as mx

_ADALN_LN_KERNEL = mx.fast.metal_kernel(
    name="wan_adaln_layernorm",
    input_names=["x", "scale", "shift"],
    output_names=["out"],
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint D = 5120;
        constexpr uint TG = 256;
        constexpr uint EPT = D / TG;
        threadgroup float sm_sum[8];
        threadgroup float sm_sq[8];

        uint base = row * D;
        float vals[EPT];
        float s1 = 0.0f;
        float s2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            float v = float(x[base + col]);
            vals[i] = v;
            s1 += v;
            s2 += v * v;
        }
        s1 = simd_sum(s1);
        s2 = simd_sum(s2);
        if (simd_lane == 0) {
            sm_sum[simd_id] = s1;
            sm_sq[simd_id] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float ts1 = (simd_lane < 8) ? sm_sum[simd_lane] : 0.0f;
            float ts2 = (simd_lane < 8) ? sm_sq[simd_lane] : 0.0f;
            ts1 = simd_sum(ts1);
            ts2 = simd_sum(ts2);
            if (simd_lane == 0) {
                float m = ts1 * (1.0f / 5120.0f);
                float v = max(ts2 * (1.0f / 5120.0f) - m * m, 0.0f);
                sm_sum[0] = m;
                sm_sq[0] = rsqrt(v + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = sm_sum[0];
        float inv_std = sm_sq[0];

        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            float n = (vals[i] - mean) * inv_std;
            out[base + col] = bfloat16_t(n * (1.0f + scale[col]) + shift[col]);
        }
    """,
)

_GATED_RES_ADD_KERNEL = mx.fast.metal_kernel(
    name="wan_gated_res_add_v8",
    input_names=["x", "y", "gate"],
    output_names=["out"],
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        ulong base_v = ulong(row) * 640ul;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 5u; ++i) {
            uint c8 = tid + i * 128u;
            uint4 xv = ((device const uint4*)x)[base_v + c8];
            uint4 yv = ((device const uint4*)y)[base_v + c8];
            device const float* gp = gate + c8 * 8u;
            bfloat16_t xb[8], yb[8], ob[8];
            *((thread uint4*)xb) = xv;
            *((thread uint4*)yb) = yv;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 8u; ++k) {
                ob[k] = bfloat16_t(float(xb[k]) + float(yb[k]) * gp[k]);
            }
            ((device uint4*)out)[base_v + c8] = *((thread uint4*)ob);
        }
    """,
)

_GATED_RES_LN3_KERNEL = mx.fast.metal_kernel(
    name="wan_gated_res_ln3",
    input_names=["x", "attn_out", "gate", "ln_w", "ln_b"],
    output_names=["x_out", "ln_out"],
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint D = 5120;
        constexpr uint TG = 256;
        constexpr uint EPT = D / TG;
        threadgroup float sm_sum[8];
        threadgroup float sm_sq[8];

        uint base = row * D;
        float vals[EPT];
        float s1 = 0.0f;
        float s2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            float v = float(x[base + col]) + float(attn_out[base + col]) * gate[col];
            bfloat16_t vb = bfloat16_t(v);
            x_out[base + col] = vb;
            float vf = float(vb);
            vals[i] = vf;
            s1 += vf;
            s2 += vf * vf;
        }
        s1 = simd_sum(s1);
        s2 = simd_sum(s2);
        if (simd_lane == 0) {
            sm_sum[simd_id] = s1;
            sm_sq[simd_id] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float ts1 = (simd_lane < 8) ? sm_sum[simd_lane] : 0.0f;
            float ts2 = (simd_lane < 8) ? sm_sq[simd_lane] : 0.0f;
            ts1 = simd_sum(ts1);
            ts2 = simd_sum(ts2);
            if (simd_lane == 0) {
                float m = ts1 * (1.0f / 5120.0f);
                float v = max(ts2 * (1.0f / 5120.0f) - m * m, 0.0f);
                sm_sum[0] = m;
                sm_sq[0] = rsqrt(v + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = sm_sum[0];
        float inv_std = sm_sq[0];

        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            float n = (vals[i] - mean) * inv_std;
            ln_out[base + col] = bfloat16_t(n * float(ln_w[col]) + float(ln_b[col]));
        }
    """,
)

_RES_ADALN_KERNEL = mx.fast.metal_kernel(
    name="wan_res_adaln",
    input_names=["x", "ca", "scale", "shift"],
    output_names=["x_out", "h_out"],
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint D = 5120;
        constexpr uint TG = 256;
        constexpr uint EPT = D / TG;
        threadgroup float sm_sum[8];
        threadgroup float sm_sq[8];

        uint base = row * D;
        float vals[EPT];
        float s1 = 0.0f;
        float s2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            float v = float(x[base + col]) + float(ca[base + col]);
            bfloat16_t vb = bfloat16_t(v);
            x_out[base + col] = vb;
            float vf = float(vb);
            vals[i] = vf;
            s1 += vf;
            s2 += vf * vf;
        }
        s1 = simd_sum(s1);
        s2 = simd_sum(s2);
        if (simd_lane == 0) {
            sm_sum[simd_id] = s1;
            sm_sq[simd_id] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float ts1 = (simd_lane < 8) ? sm_sum[simd_lane] : 0.0f;
            float ts2 = (simd_lane < 8) ? sm_sq[simd_lane] : 0.0f;
            ts1 = simd_sum(ts1);
            ts2 = simd_sum(ts2);
            if (simd_lane == 0) {
                float m = ts1 * (1.0f / 5120.0f);
                float v = max(ts2 * (1.0f / 5120.0f) - m * m, 0.0f);
                sm_sum[0] = m;
                sm_sq[0] = rsqrt(v + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = sm_sum[0];
        float inv_std = sm_sq[0];

        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            float n = (vals[i] - mean) * inv_std;
            h_out[base + col] = bfloat16_t(n * (1.0f + scale[col]) + shift[col]);
        }
    """,
)

_RMSNORM_ROPE_TRANSPOSE_KERNEL = mx.fast.metal_kernel(
    name="wan_rmsnorm_rope_transpose",
    input_names=["x", "weight", "cos_tab", "sin_tab"],
    output_names=["out"],
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint S = threadgroups_per_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint D = 5120;
        constexpr uint TG = 256;
        constexpr uint PAIRS_PER_T = (D / 2) / TG;
        threadgroup float sm_sq[8];

        uint base = row * D;
        float v0[PAIRS_PER_T];
        float v1[PAIRS_PER_T];
        float s2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < PAIRS_PER_T; ++i) {
            uint p = tid + i * TG;
            uint c0 = p * 2;
            float a = float(x[base + c0]);
            float b = float(x[base + c0 + 1]);
            v0[i] = a;
            v1[i] = b;
            s2 += a * a + b * b;
        }
        s2 = simd_sum(s2);
        if (simd_lane == 0) {
            sm_sq[simd_id] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float ts = (simd_lane < 8) ? sm_sq[simd_lane] : 0.0f;
            ts = simd_sum(ts);
            if (simd_lane == 0) {
                sm_sq[0] = rsqrt(ts * (1.0f / 5120.0f) + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sm_sq[0];

        uint rope_base = row * 64;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < PAIRS_PER_T; ++i) {
            uint p = tid + i * TG;
            uint c0 = p * 2;
            uint head = p >> 6;
            uint dp = p & 63;
            float a = v0[i] * inv_rms * float(weight[c0]);
            float b = v1[i] * inv_rms * float(weight[c0 + 1]);
            float cs = cos_tab[rope_base + dp];
            float sn = sin_tab[rope_base + dp];
            float y0 = a * cs - b * sn;
            float y1 = a * sn + b * cs;
            uint out_idx = (head * S + row) * 128 + dp * 2;
            out[out_idx] = bfloat16_t(y0);
            out[out_idx + 1] = bfloat16_t(y1);
        }
    """,
)

_RMSNORM_TRANSPOSE_KERNEL = mx.fast.metal_kernel(
    name="wan_rmsnorm_transpose",
    input_names=["x", "weight"],
    output_names=["out"],
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint S = threadgroups_per_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_id = simdgroup_index_in_threadgroup;
        constexpr uint D = 5120;
        constexpr uint TG = 256;
        constexpr uint EPT = D / TG;
        threadgroup float sm_sq[8];

        uint base = row * D;
        float vals[EPT];
        float s2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            float v = float(x[base + col]);
            vals[i] = v;
            s2 += v * v;
        }
        s2 = simd_sum(s2);
        if (simd_lane == 0) {
            sm_sq[simd_id] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float ts = (simd_lane < 8) ? sm_sq[simd_lane] : 0.0f;
            ts = simd_sum(ts);
            if (simd_lane == 0) {
                sm_sq[0] = rsqrt(ts * (1.0f / 5120.0f) + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sm_sq[0];

        #pragma clang loop unroll(full)
        for (uint i = 0; i < EPT; ++i) {
            uint col = tid + i * TG;
            uint head = col >> 7;
            uint d = col & 127;
            float y = vals[i] * inv_rms * float(weight[col]);
            out[(head * S + row) * 128 + d] = bfloat16_t(y);
        }
    """,
)

_TRANSPOSE_HEADS_KERNEL = mx.fast.metal_kernel(
    name="wan_transpose_heads",
    input_names=["x"],
    output_names=["out"],
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint S = threadgroups_per_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        constexpr uint D = 5120;
        constexpr uint TG = 256;
        uint base = row * D;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 20; ++i) {
            uint col = tid + i * TG;
            uint head = col >> 7;
            uint d = col & 127;
            out[(head * S + row) * 128 + d] = x[base + col];
        }
    """,
)

_GELU_FAST_KERNEL = mx.fast.metal_kernel(
    name="wan_gelu_tanh_v8",
    input_names=["x"],
    output_names=["out"],
    source="""
        ulong idx = ulong(thread_position_in_grid.x);
        uint4 xv = ((device const uint4*)x)[idx];
        bfloat16_t xb[8], ob[8];
        *((thread uint4*)xb) = xv;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i) {
            float v = float(xb[i]);
            float y;
            if (v > 10.0f) {
                y = v;
            } else if (v < -10.0f) {
                y = 0.0f;
            } else {
                float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
                y = 0.5f * v * (1.0f + tanh(c));
            }
            ob[i] = bfloat16_t(y);
        }
        ((device uint4*)out)[idx] = *((thread uint4*)ob);
    """,
)

def metal_adaln_layernorm(x, scale, shift):
    b, s, d = x.shape
    return _ADALN_LN_KERNEL(
        inputs=[x, scale.reshape(-1), shift.reshape(-1)],
        grid=(s * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, s, d)],
        output_dtypes=[x.dtype],
    )[0]

def metal_gated_res_add(x, y, gate):
    b, s, d = x.shape
    return _GATED_RES_ADD_KERNEL(
        inputs=[x, y, gate.reshape(-1)],
        grid=(s * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, s, d)],
        output_dtypes=[x.dtype],
    )[0]

def metal_gated_res_ln3(x, attn_out, gate, ln_w, ln_b):
    b, s, d = x.shape
    return _GATED_RES_LN3_KERNEL(
        inputs=[x, attn_out, gate.reshape(-1), ln_w, ln_b],
        grid=(s * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, s, d), (b, s, d)],
        output_dtypes=[x.dtype, x.dtype],
    )

def metal_res_adaln(x, ca, scale, shift):
    b, s, d = x.shape
    return _RES_ADALN_KERNEL(
        inputs=[x, ca, scale.reshape(-1), shift.reshape(-1)],
        grid=(s * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, s, d), (b, s, d)],
        output_dtypes=[x.dtype, x.dtype],
    )

def metal_rmsnorm_rope_transpose(x, weight, cos_tab, sin_tab):
    b, s, d = x.shape
    return _RMSNORM_ROPE_TRANSPOSE_KERNEL(
        inputs=[x, weight, cos_tab, sin_tab],
        grid=(s * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, 40, s, 128)],
        output_dtypes=[x.dtype],
    )[0]

def metal_rmsnorm_transpose(x, weight):
    b, s, d = x.shape
    return _RMSNORM_TRANSPOSE_KERNEL(
        inputs=[x, weight],
        grid=(s * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, 40, s, 128)],
        output_dtypes=[x.dtype],
    )[0]

def metal_transpose_heads(x):
    b, s, d = x.shape
    return _TRANSPOSE_HEADS_KERNEL(
        inputs=[x],
        grid=(s * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, 40, s, 128)],
        output_dtypes=[x.dtype],
    )[0]

def metal_gelu(x):
    return _GELU_FAST_KERNEL(
        inputs=[x],
        grid=(x.size // 8, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]

_FA2_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_FA2_DUAL_KERNEL = mx.fast.metal_kernel(
    name="wan_fa2_dual_q64_k16_v8",
    input_names=["Q", "K", "V", "Kr", "Vr", "params"],
    output_names=["Out"],
    header=_FA2_HEADER,
    source="""
        uint q_blk = threadgroup_position_in_grid.x;
        uint f_idx = threadgroup_position_in_grid.y;
        uint h_idx = threadgroup_position_in_grid.z;
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        uint S_gen = params[0];
        uint S_ref = params[1];
        uint hw = params[2];
        uint f_ref = params[3];

        uint q_frame_base = f_idx * hw;
        uint q_local_start = q_blk * 64u;

        threadgroup bfloat K_sm[16 * 136];
        threadgroup bfloat V_sm[16 * 136];
        constexpr float LOG2E_SCALE = 0.12751743518534824f;

        uint col_v = tid & 15u;
        uint row_b = tid >> 4;
        ulong q_head_off = ulong(h_idx) * ulong(S_gen) * 128ul;

        simdgroup_matrix<bfloat, 8, 8> q_mat[16];
        simdgroup_matrix<float, 8, 8> o_mat[16];

        uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
        uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);

        uint qr = q_local_start + sg_id * 8u + lane_row;
        bool qv = (qr < hw);
        ulong qbase = q_head_off + ulong(q_frame_base + qr) * 128ul + ulong(lane_col);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < 16; ++dt) {
            if (qv) {
                q_mat[dt].thread_elements()[0] = bfloat(float(Q[qbase + dt * 8u]) * LOG2E_SCALE);
                q_mat[dt].thread_elements()[1] = bfloat(float(Q[qbase + dt * 8u + 1u]) * LOG2E_SCALE);
            } else {
                q_mat[dt].thread_elements()[0] = bfloat(0.0f);
                q_mat[dt].thread_elements()[1] = bfloat(0.0f);
            }
            o_mat[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m_i = -1e30f;
        float l_i = 0.0f;

        ulong k_head_off = ulong(h_idx) * ulong(S_gen) * 128ul;
        uint n_self_tiles = (S_gen + 15u) >> 4;

        for (uint kt_blk = 0; kt_blk < n_self_tiles; ++kt_blk) {
            uint k_base = kt_blk << 4;
            uint k_row = k_base + row_b;
            threadgroup uint4* dk = (threadgroup uint4*)(K_sm + row_b * 136u) + col_v;
            threadgroup uint4* dv = (threadgroup uint4*)(V_sm + row_b * 136u) + col_v;
            if (k_row < S_gen) {
                ulong off = k_head_off + ulong(k_row) * 128ul;
                *dk = *((device const uint4*)(K + off) + col_v);
                *dv = *((device const uint4*)(V + off) + col_v);
            } else {
                *dk = uint4(0);
                *dv = uint4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                simdgroup_matrix<bfloat, 8, 8> k0, k1;
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
            }

            uint c0 = k_base + lane_col;
            uint c1 = k_base + 8u + lane_col;
            float v00 = (c0 < S_gen) ? s0_acc.thread_elements()[0] : -1e30f;
            float v01 = (c0 + 1u < S_gen) ? s0_acc.thread_elements()[1] : -1e30f;
            float v10 = (c1 < S_gen) ? s1_acc.thread_elements()[0] : -1e30f;
            float v11 = (c1 + 1u < S_gen) ? s1_acc.thread_elements()[1] : -1e30f;

            float rmax = max(max(v00, v01), max(v10, v11));
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            float m_new = max(m_i, rmax);
            float alpha = fast::exp2(m_i - m_new);

            float p00 = (c0 < S_gen) ? fast::exp2(v00 - m_new) : 0.0f;
            float p01 = (c0 + 1u < S_gen) ? fast::exp2(v01 - m_new) : 0.0f;
            float p10 = (c1 < S_gen) ? fast::exp2(v10 - m_new) : 0.0f;
            float p11 = (c1 + 1u < S_gen) ? fast::exp2(v11 - m_new) : 0.0f;

            simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
            p0_mat.thread_elements()[0] = bfloat(p00);
            p0_mat.thread_elements()[1] = bfloat(p01);
            p1_mat.thread_elements()[0] = bfloat(p10);
            p1_mat.thread_elements()[1] = bfloat(p11);

            float rsum = (p00 + p01) + (p10 + p11);
            rsum += simd_shuffle_xor(rsum, 1);
            rsum += simd_shuffle_xor(rsum, 8);
            l_i = l_i * alpha + rsum;
            m_i = m_new;

            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                o_mat[dt].thread_elements()[0] *= alpha;
                o_mat[dt].thread_elements()[1] *= alpha;
            }

            #pragma clang loop unroll(full)
            for (uint dg = 0; dg < 2; ++dg) {
                simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) {
                    simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) {
                    simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint dg = 0; dg < 2; ++dg) {
                simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) {
                    simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) {
                    simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (f_idx >= 1u && (f_idx - 1u) < f_ref) {
            uint ref_start = (f_idx - 1u) * hw;
            ulong kr_head_off = ulong(h_idx) * ulong(S_ref) * 128ul;
            uint n_ref_tiles = (hw + 15u) >> 4;
            for (uint kt_blk = 0; kt_blk < n_ref_tiles; ++kt_blk) {
                uint k_base = kt_blk << 4;
                uint k_loc = k_base + row_b;
                threadgroup uint4* dk = (threadgroup uint4*)(K_sm + row_b * 136u) + col_v;
                threadgroup uint4* dv = (threadgroup uint4*)(V_sm + row_b * 136u) + col_v;
                if (k_loc < hw) {
                    ulong off = kr_head_off + ulong(ref_start + k_loc) * 128ul;
                    *dk = *((device const uint4*)(Kr + off) + col_v);
                    *dv = *((device const uint4*)(Vr + off) + col_v);
                } else {
                    *dk = uint4(0);
                    *dv = uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    simdgroup_matrix<bfloat, 8, 8> k0, k1;
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                    simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
                }

                uint c0 = k_base + lane_col;
                uint c1 = k_base + 8u + lane_col;
                float v00 = (c0 < hw) ? s0_acc.thread_elements()[0] : -1e30f;
                float v01 = (c0 + 1u < hw) ? s0_acc.thread_elements()[1] : -1e30f;
                float v10 = (c1 < hw) ? s1_acc.thread_elements()[0] : -1e30f;
                float v11 = (c1 + 1u < hw) ? s1_acc.thread_elements()[1] : -1e30f;

                float rmax = max(max(v00, v01), max(v10, v11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8));
                float m_new = max(m_i, rmax);
                float alpha = fast::exp2(m_i - m_new);

                float p00 = (c0 < hw) ? fast::exp2(v00 - m_new) : 0.0f;
                float p01 = (c0 + 1u < hw) ? fast::exp2(v01 - m_new) : 0.0f;
                float p10 = (c1 < hw) ? fast::exp2(v10 - m_new) : 0.0f;
                float p11 = (c1 + 1u < hw) ? fast::exp2(v11 - m_new) : 0.0f;

                simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
                p0_mat.thread_elements()[0] = bfloat(p00);
                p0_mat.thread_elements()[1] = bfloat(p01);
                p1_mat.thread_elements()[0] = bfloat(p10);
                p1_mat.thread_elements()[1] = bfloat(p11);

                float rsum = (p00 + p01) + (p10 + p11);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 8);
                l_i = l_i * alpha + rsum;
                m_i = m_new;

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    o_mat[dt].thread_elements()[0] *= alpha;
                    o_mat[dt].thread_elements()[1] *= alpha;
                }

                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        float inv_l = 1.0f / l_i;
        if (qv) {
            ulong dst = ulong(q_frame_base + qr) * 5120ul + ulong(h_idx) * 128ul + ulong(lane_col);
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                Out[dst + dt * 8u] = bfloat16_t(o_mat[dt].thread_elements()[0] * inv_l);
                Out[dst + dt * 8u + 1u] = bfloat16_t(o_mat[dt].thread_elements()[1] * inv_l);
            }
        }
    """,
)

def metal_fa2_dual(q, k, v, kr, vr, f_gen, hw, f_ref):
    s_gen = q.shape[2]
    s_ref = kr.shape[2]
    q_blks = (hw + 63) // 64
    params = mx.array([s_gen, s_ref, hw, f_ref], dtype=mx.uint32)
    return _FA2_DUAL_KERNEL(
        inputs=[q, k, v, kr, vr, params],
        grid=(q_blks * 256, f_gen, 40),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, s_gen, 5120)],
        output_dtypes=[q.dtype],
    )[0]

_POOL_Q64_KERNEL = mx.fast.metal_kernel(
    name="wan_pool_q64",
    input_names=["Q", "params"],
    output_names=["Qp"],
    header=_FA2_HEADER,
    source="""
        uint q_blk = threadgroup_position_in_grid.x;
        uint f_idx = threadgroup_position_in_grid.y;
        uint h_idx = threadgroup_position_in_grid.z;
        uint d = thread_position_in_threadgroup.x;
        uint S_gen = params[0];
        uint hw = params[1];
        uint q_blks = params[2];
        uint f_gen = params[3];

        uint start = q_blk * 64u;
        uint end = min(start + 64u, hw);
        uint cnt = (end > start) ? (end - start) : 1u;
        ulong base = ulong(h_idx) * ulong(S_gen) * 128ul + ulong(f_idx * hw + start) * 128ul + ulong(d);
        float acc = 0.0f;
        for (uint r = 0; r < (end - start); ++r) {
            acc += float(Q[base + ulong(r) * 128ul]);
        }
        ulong out_idx = (ulong(h_idx) * ulong(f_gen * q_blks) + ulong(f_idx * q_blks + q_blk)) * 128ul + ulong(d);
        Qp[out_idx] = bfloat16_t(acc / float(cnt));
    """,
)

_POOL_K64_KERNEL = mx.fast.metal_kernel(
    name="wan_pool_k64",
    input_names=["K", "params"],
    output_names=["Kp"],
    header=_FA2_HEADER,
    source="""
        uint k_blk = threadgroup_position_in_grid.x;
        uint h_idx = threadgroup_position_in_grid.z;
        uint d = thread_position_in_threadgroup.x;
        uint S_gen = params[0];
        uint n_kblks = params[1];

        uint start = k_blk * 64u;
        uint end = min(start + 64u, S_gen);
        uint cnt = (end > start) ? (end - start) : 1u;
        ulong base = ulong(h_idx) * ulong(S_gen) * 128ul + ulong(start) * 128ul + ulong(d);
        float acc = 0.0f;
        for (uint r = 0; r < (end - start); ++r) {
            acc += float(K[base + ulong(r) * 128ul]);
        }
        ulong out_idx = (ulong(h_idx) * ulong(n_kblks) + ulong(k_blk)) * 128ul + ulong(d);
        Kp[out_idx] = bfloat16_t(acc / float(cnt));
    """,
)

_TOPK_HEADER = """
#include <metal_stdlib>
using namespace metal;
static inline uint float_to_order_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
"""

_BLOCK_TOPK64_KERNEL = mx.fast.metal_kernel(
    name="wan_block_topk64",
    input_names=["scores", "params"],
    output_names=["blk_idx"],
    header=_TOPK_HEADER,
    source="""
        uint q_blk = threadgroup_position_in_grid.x;
        uint f_idx = threadgroup_position_in_grid.y;
        uint h_idx = threadgroup_position_in_grid.z;
        uint tid = thread_position_in_threadgroup.x;

        uint q_blks = params[0];
        uint f_gen = params[1];
        uint n_kblks = params[2];
        uint k_sel = params[3];
        uint hw = params[4];

        uint row_id = h_idx * (f_gen * q_blks) + f_idx * q_blks + q_blk;
        device uint* dst = blk_idx + ulong(row_id) * ulong(k_sel);

        if (n_kblks <= k_sel) {
            for (uint i = tid; i < n_kblks; i += 128u) {
                dst[i] = i;
            }
            return;
        }

        device const bfloat16_t* sc_in = scores + ulong(row_id) * ulong(n_kblks);
        threadgroup float sc[2048];
        threadgroup atomic_uint hist[2048];

        for (uint i = tid; i < 2048u; i += 128u) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }

        uint f_lo = f_idx * hw;
        uint f_hi = f_lo + hw;
        for (uint kb = tid; kb < n_kblks; kb += 128u) {
            uint k_lo = kb * 64u;
            uint k_hi = k_lo + 64u;
            float v = float(sc_in[kb]);
            if (k_lo < hw || (k_hi > f_lo && k_lo < f_hi)) {
                v = 1e9f;
            }
            sc[kb] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = tid; kb < n_kblks; kb += 128u) {
            uint bin = float_to_order_key(sc[kb]) >> 21;
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup uint cut_bin;
        threadgroup atomic_uint out_cnt;
        if (tid == 0u) {
            uint acc = 0u;
            uint cb = 0u;
            for (int bin = 2047; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= k_sel) {
                    cb = uint(bin);
                    break;
                }
                acc += c;
            }
            cut_bin = cb;
            atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cb = cut_bin;
        for (uint kb = tid; kb < n_kblks; kb += 128u) {
            uint bin = float_to_order_key(sc[kb]) >> 21;
            if (bin > cb) {
                uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (idx < k_sel) dst[idx] = kb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = tid; kb < n_kblks; kb += 128u) {
            uint bin = float_to_order_key(sc[kb]) >> 21;
            if (bin == cb) {
                uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (idx < k_sel) dst[idx] = kb;
            }
        }
    """,
)

_FA2_DUAL_SPARSE_KERNEL = mx.fast.metal_kernel(
    name="wan_fa2_dual_sparse_q64_k16_v8",
    input_names=["Q", "K", "V", "Kr", "Vr", "blk_idx", "params"],
    output_names=["Out"],
    header=_FA2_HEADER,
    source="""
        uint q_blk = threadgroup_position_in_grid.x;
        uint f_idx = threadgroup_position_in_grid.y;
        uint h_idx = threadgroup_position_in_grid.z;
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        uint S_gen = params[0];
        uint S_ref = params[1];
        uint hw = params[2];
        uint f_ref = params[3];
        uint q_blks = params[4];
        uint f_gen = params[5];
        uint k_sel = params[6];

        uint q_frame_base = f_idx * hw;
        uint q_local_start = q_blk * 64u;

        threadgroup bfloat K_sm[16 * 136];
        threadgroup bfloat V_sm[16 * 136];
        constexpr float LOG2E_SCALE = 0.12751743518534824f;

        uint col_v = tid & 15u;
        uint row_b = tid >> 4;
        ulong q_head_off = ulong(h_idx) * ulong(S_gen) * 128ul;

        simdgroup_matrix<bfloat, 8, 8> q_mat[16];
        simdgroup_matrix<float, 8, 8> o_mat[16];

        uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
        uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);

        uint qr = q_local_start + sg_id * 8u + lane_row;
        bool qv = (qr < hw);
        ulong qbase = q_head_off + ulong(q_frame_base + qr) * 128ul + ulong(lane_col);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < 16; ++dt) {
            if (qv) {
                q_mat[dt].thread_elements()[0] = bfloat(float(Q[qbase + dt * 8u]) * LOG2E_SCALE);
                q_mat[dt].thread_elements()[1] = bfloat(float(Q[qbase + dt * 8u + 1u]) * LOG2E_SCALE);
            } else {
                q_mat[dt].thread_elements()[0] = bfloat(0.0f);
                q_mat[dt].thread_elements()[1] = bfloat(0.0f);
            }
            o_mat[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m_i = -1e30f;
        float l_i = 0.0f;

        ulong k_head_off = ulong(h_idx) * ulong(S_gen) * 128ul;
        ulong sel_row_base = (ulong(h_idx) * ulong(f_gen * q_blks) + ulong(f_idx * q_blks + q_blk)) * ulong(k_sel);

        for (uint bi = 0; bi < k_sel; ++bi) {
            uint k_blk_start = blk_idx[sel_row_base + bi] * 64u;
            for (uint sub = 0; sub < 4u; ++sub) {
                uint k_base = k_blk_start + (sub << 4);
                if (k_base >= S_gen) break;
                uint k_row = k_base + row_b;
                threadgroup uint4* dk = (threadgroup uint4*)(K_sm + row_b * 136u) + col_v;
                threadgroup uint4* dv = (threadgroup uint4*)(V_sm + row_b * 136u) + col_v;
                if (k_row < S_gen) {
                    ulong off = k_head_off + ulong(k_row) * 128ul;
                    *dk = *((device const uint4*)(K + off) + col_v);
                    *dv = *((device const uint4*)(V + off) + col_v);
                } else {
                    *dk = uint4(0);
                    *dv = uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    simdgroup_matrix<bfloat, 8, 8> k0, k1;
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                    simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
                }

                uint c0 = k_base + lane_col;
                uint c1 = k_base + 8u + lane_col;
                float v00 = (c0 < S_gen) ? s0_acc.thread_elements()[0] : -1e30f;
                float v01 = (c0 + 1u < S_gen) ? s0_acc.thread_elements()[1] : -1e30f;
                float v10 = (c1 < S_gen) ? s1_acc.thread_elements()[0] : -1e30f;
                float v11 = (c1 + 1u < S_gen) ? s1_acc.thread_elements()[1] : -1e30f;

                float rmax = max(max(v00, v01), max(v10, v11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8));
                float m_new = max(m_i, rmax);
                float alpha = fast::exp2(m_i - m_new);

                float p00 = (c0 < S_gen) ? fast::exp2(v00 - m_new) : 0.0f;
                float p01 = (c0 + 1u < S_gen) ? fast::exp2(v01 - m_new) : 0.0f;
                float p10 = (c1 < S_gen) ? fast::exp2(v10 - m_new) : 0.0f;
                float p11 = (c1 + 1u < S_gen) ? fast::exp2(v11 - m_new) : 0.0f;

                simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
                p0_mat.thread_elements()[0] = bfloat(p00);
                p0_mat.thread_elements()[1] = bfloat(p01);
                p1_mat.thread_elements()[0] = bfloat(p10);
                p1_mat.thread_elements()[1] = bfloat(p11);

                float rsum = (p00 + p01) + (p10 + p11);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 8);
                l_i = l_i * alpha + rsum;
                m_i = m_new;

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    o_mat[dt].thread_elements()[0] *= alpha;
                    o_mat[dt].thread_elements()[1] *= alpha;
                }

                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (f_idx >= 1u && (f_idx - 1u) < f_ref) {
            uint ref_start = (f_idx - 1u) * hw;
            ulong kr_head_off = ulong(h_idx) * ulong(S_ref) * 128ul;
            uint n_ref_tiles = (hw + 15u) >> 4;
            for (uint kt_blk = 0; kt_blk < n_ref_tiles; ++kt_blk) {
                uint k_base = kt_blk << 4;
                uint k_loc = k_base + row_b;
                threadgroup uint4* dk = (threadgroup uint4*)(K_sm + row_b * 136u) + col_v;
                threadgroup uint4* dv = (threadgroup uint4*)(V_sm + row_b * 136u) + col_v;
                if (k_loc < hw) {
                    ulong off = kr_head_off + ulong(ref_start + k_loc) * 128ul;
                    *dk = *((device const uint4*)(Kr + off) + col_v);
                    *dv = *((device const uint4*)(Vr + off) + col_v);
                } else {
                    *dk = uint4(0);
                    *dv = uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    simdgroup_matrix<bfloat, 8, 8> k0, k1;
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                    simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
                }

                uint c0 = k_base + lane_col;
                uint c1 = k_base + 8u + lane_col;
                float v00 = (c0 < hw) ? s0_acc.thread_elements()[0] : -1e30f;
                float v01 = (c0 + 1u < hw) ? s0_acc.thread_elements()[1] : -1e30f;
                float v10 = (c1 < hw) ? s1_acc.thread_elements()[0] : -1e30f;
                float v11 = (c1 + 1u < hw) ? s1_acc.thread_elements()[1] : -1e30f;

                float rmax = max(max(v00, v01), max(v10, v11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8));
                float m_new = max(m_i, rmax);
                float alpha = fast::exp2(m_i - m_new);

                float p00 = (c0 < hw) ? fast::exp2(v00 - m_new) : 0.0f;
                float p01 = (c0 + 1u < hw) ? fast::exp2(v01 - m_new) : 0.0f;
                float p10 = (c1 < hw) ? fast::exp2(v10 - m_new) : 0.0f;
                float p11 = (c1 + 1u < hw) ? fast::exp2(v11 - m_new) : 0.0f;

                simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
                p0_mat.thread_elements()[0] = bfloat(p00);
                p0_mat.thread_elements()[1] = bfloat(p01);
                p1_mat.thread_elements()[0] = bfloat(p10);
                p1_mat.thread_elements()[1] = bfloat(p11);

                float rsum = (p00 + p01) + (p10 + p11);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 8);
                l_i = l_i * alpha + rsum;
                m_i = m_new;

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    o_mat[dt].thread_elements()[0] *= alpha;
                    o_mat[dt].thread_elements()[1] *= alpha;
                }

                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        float inv_l = 1.0f / l_i;
        if (qv) {
            ulong dst = ulong(q_frame_base + qr) * 5120ul + ulong(h_idx) * 128ul + ulong(lane_col);
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                Out[dst + dt * 8u] = bfloat16_t(o_mat[dt].thread_elements()[0] * inv_l);
                Out[dst + dt * 8u + 1u] = bfloat16_t(o_mat[dt].thread_elements()[1] * inv_l);
            }
        }
    """,
)

def metal_fa2_dual_sparse(q, k, v, kr, vr, f_gen, hw, f_ref, density=0.20):
    if density >= 0.999:
        return metal_fa2_dual(q, k, v, kr, vr, f_gen, hw, f_ref)
    s_gen = q.shape[2]
    s_ref = kr.shape[2]
    q_blks = (hw + 63) // 64
    n_kblks = (s_gen + 63) // 64
    min_keep = min(n_kblks, 2 * q_blks + 2)
    k_sel = min(n_kblks, max(min_keep, int(round(n_kblks * density))))
    if k_sel >= n_kblks or n_kblks > 2048:
        return metal_fa2_dual(q, k, v, kr, vr, f_gen, hw, f_ref)

    pq_params = mx.array([s_gen, hw, q_blks, f_gen], dtype=mx.uint32)
    pk_params = mx.array([s_gen, n_kblks], dtype=mx.uint32)
    qp = _POOL_Q64_KERNEL(
        inputs=[q, pq_params],
        grid=(q_blks * 128, f_gen, 40),
        threadgroup=(128, 1, 1),
        output_shapes=[(40, f_gen * q_blks, 128)],
        output_dtypes=[mx.bfloat16],
    )[0]
    kp = _POOL_K64_KERNEL(
        inputs=[k, pk_params],
        grid=(n_kblks * 128, 1, 40),
        threadgroup=(128, 1, 1),
        output_shapes=[(40, n_kblks, 128)],
        output_dtypes=[mx.bfloat16],
    )[0]
    scores = mx.matmul(qp, kp.transpose(0, 2, 1))
    tk_params = mx.array([q_blks, f_gen, n_kblks, k_sel, hw], dtype=mx.uint32)
    blk_idx = _BLOCK_TOPK64_KERNEL(
        inputs=[scores, tk_params],
        grid=(q_blks * 128, f_gen, 40),
        threadgroup=(128, 1, 1),
        output_shapes=[(40, f_gen * q_blks, k_sel)],
        output_dtypes=[mx.uint32],
    )[0]
    fa_params = mx.array([s_gen, s_ref, hw, f_ref, q_blks, f_gen, k_sel], dtype=mx.uint32)
    return _FA2_DUAL_SPARSE_KERNEL(
        inputs=[q, k, v, kr, vr, blk_idx, fa_params],
        grid=(q_blks * 256, f_gen, 40),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, s_gen, 5120)],
        output_dtypes=[q.dtype],
    )[0]

_QUANT_KV_INT8_KERNEL = mx.fast.metal_kernel(
    name="wan_quant_kv_int8",
    input_names=["X", "params"],
    output_names=["Q_out", "S_out"],
    header=_FA2_HEADER,
    source="""
        uint row = threadgroup_position_in_grid.x;
        uint h_idx = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint S = params[0];
        ulong row_id = ulong(h_idx) * ulong(S) + ulong(row);
        ulong base = row_id * 128ul + ulong(lane) * 4ul;

        float v0 = float(X[base]);
        float v1 = float(X[base + 1ul]);
        float v2 = float(X[base + 2ul]);
        float v3 = float(X[base + 3ul]);
        float amax = max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3)));
        amax = simd_max(amax);
        float scale = max(amax * (1.0f / 127.0f), 1e-8f);
        float inv_s = 1.0f / scale;

        Q_out[base] = char(rint(clamp(v0 * inv_s, -127.0f, 127.0f)));
        Q_out[base + 1ul] = char(rint(clamp(v1 * inv_s, -127.0f, 127.0f)));
        Q_out[base + 2ul] = char(rint(clamp(v2 * inv_s, -127.0f, 127.0f)));
        Q_out[base + 3ul] = char(rint(clamp(v3 * inv_s, -127.0f, 127.0f)));
        if (lane == 0u) {
            S_out[row_id] = half(scale);
        }
    """,
)

_FA2_DUAL_SPARSE_INT8_KERNEL = mx.fast.metal_kernel(
    name="wan_fa2_dual_sparse_int8_q64_k16_v8",
    input_names=["Q", "K", "V", "Kr_q", "Kr_s", "Vr_q", "Vr_s", "blk_idx", "params"],
    output_names=["Out"],
    header=_FA2_HEADER,
    source="""
        uint q_blk = threadgroup_position_in_grid.x;
        uint f_idx = threadgroup_position_in_grid.y;
        uint h_idx = threadgroup_position_in_grid.z;
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        uint S_gen = params[0];
        uint S_ref = params[1];
        uint hw = params[2];
        uint f_ref = params[3];
        uint q_blks = params[4];
        uint f_gen = params[5];
        uint k_sel = params[6];
        uint is_dense = params[7];

        uint q_frame_base = f_idx * hw;
        uint q_local_start = q_blk * 64u;

        threadgroup bfloat K_sm[16 * 136];
        threadgroup bfloat V_sm[16 * 136];
        constexpr float LOG2E_SCALE = 0.12751743518534824f;

        uint col_v = tid & 15u;
        uint row_b = tid >> 4;
        ulong q_head_off = ulong(h_idx) * ulong(S_gen) * 128ul;

        simdgroup_matrix<bfloat, 8, 8> q_mat[16];
        simdgroup_matrix<float, 8, 8> o_mat[16];

        uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
        uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);

        uint qr = q_local_start + sg_id * 8u + lane_row;
        bool qv = (qr < hw);
        ulong qbase = q_head_off + ulong(q_frame_base + qr) * 128ul + ulong(lane_col);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < 16; ++dt) {
            if (qv) {
                q_mat[dt].thread_elements()[0] = bfloat(float(Q[qbase + dt * 8u]) * LOG2E_SCALE);
                q_mat[dt].thread_elements()[1] = bfloat(float(Q[qbase + dt * 8u + 1u]) * LOG2E_SCALE);
            } else {
                q_mat[dt].thread_elements()[0] = bfloat(0.0f);
                q_mat[dt].thread_elements()[1] = bfloat(0.0f);
            }
            o_mat[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m_i = -1e30f;
        float l_i = 0.0f;

        ulong k_head_off = ulong(h_idx) * ulong(S_gen) * 128ul;
        ulong sel_row_base = (ulong(h_idx) * ulong(f_gen * q_blks) + ulong(f_idx * q_blks + q_blk)) * ulong(k_sel);
        uint outer_iters = is_dense ? ((S_gen + 63u) >> 6) : k_sel;

        for (uint bi = 0; bi < outer_iters; ++bi) {
            uint k_blk_start = (is_dense ? bi : blk_idx[sel_row_base + bi]) * 64u;
            for (uint sub = 0; sub < 4u; ++sub) {
                uint k_base = k_blk_start + (sub << 4);
                if (k_base >= S_gen) break;
                uint k_row = k_base + row_b;
                threadgroup uint4* dk = (threadgroup uint4*)(K_sm + row_b * 136u) + col_v;
                threadgroup uint4* dv = (threadgroup uint4*)(V_sm + row_b * 136u) + col_v;
                if (k_row < S_gen) {
                    ulong off = k_head_off + ulong(k_row) * 128ul;
                    *dk = *((device const uint4*)(K + off) + col_v);
                    *dv = *((device const uint4*)(V + off) + col_v);
                } else {
                    *dk = uint4(0);
                    *dv = uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    simdgroup_matrix<bfloat, 8, 8> k0, k1;
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                    simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
                }

                uint c0 = k_base + lane_col;
                uint c1 = k_base + 8u + lane_col;
                float v00 = (c0 < S_gen) ? s0_acc.thread_elements()[0] : -1e30f;
                float v01 = (c0 + 1u < S_gen) ? s0_acc.thread_elements()[1] : -1e30f;
                float v10 = (c1 < S_gen) ? s1_acc.thread_elements()[0] : -1e30f;
                float v11 = (c1 + 1u < S_gen) ? s1_acc.thread_elements()[1] : -1e30f;

                float rmax = max(max(v00, v01), max(v10, v11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8));
                float m_new = max(m_i, rmax);
                float alpha = fast::exp2(m_i - m_new);

                float p00 = (c0 < S_gen) ? fast::exp2(v00 - m_new) : 0.0f;
                float p01 = (c0 + 1u < S_gen) ? fast::exp2(v01 - m_new) : 0.0f;
                float p10 = (c1 < S_gen) ? fast::exp2(v10 - m_new) : 0.0f;
                float p11 = (c1 + 1u < S_gen) ? fast::exp2(v11 - m_new) : 0.0f;

                simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
                p0_mat.thread_elements()[0] = bfloat(p00);
                p0_mat.thread_elements()[1] = bfloat(p01);
                p1_mat.thread_elements()[0] = bfloat(p10);
                p1_mat.thread_elements()[1] = bfloat(p11);

                float rsum = (p00 + p01) + (p10 + p11);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 8);
                l_i = l_i * alpha + rsum;
                m_i = m_new;

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    o_mat[dt].thread_elements()[0] *= alpha;
                    o_mat[dt].thread_elements()[1] *= alpha;
                }

                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (f_idx >= 1u && (f_idx - 1u) < f_ref) {
            uint ref_start = (f_idx - 1u) * hw;
            uint n_ref_tiles = (hw + 15u) >> 4;
            for (uint kt_blk = 0; kt_blk < n_ref_tiles; ++kt_blk) {
                uint k_base = kt_blk << 4;
                uint k_loc = k_base + row_b;
                threadgroup bfloat* dk = K_sm + row_b * 136u + col_v * 8u;
                threadgroup bfloat* dv = V_sm + row_b * 136u + col_v * 8u;
                if (k_loc < hw) {
                    ulong row_id = ulong(h_idx) * ulong(S_ref) + ulong(ref_start + k_loc);
                    ulong off = row_id * 128ul + ulong(col_v) * 8ul;
                    float sk = float(Kr_s[row_id]);
                    float sv = float(Vr_s[row_id]);
                    char4 k0 = *((device const char4*)(Kr_q + off));
                    char4 k1 = *((device const char4*)(Kr_q + off + 4ul));
                    char4 v0 = *((device const char4*)(Vr_q + off));
                    char4 v1 = *((device const char4*)(Vr_q + off + 4ul));
                    dk[0] = bfloat(float(k0.x) * sk);
                    dk[1] = bfloat(float(k0.y) * sk);
                    dk[2] = bfloat(float(k0.z) * sk);
                    dk[3] = bfloat(float(k0.w) * sk);
                    dk[4] = bfloat(float(k1.x) * sk);
                    dk[5] = bfloat(float(k1.y) * sk);
                    dk[6] = bfloat(float(k1.z) * sk);
                    dk[7] = bfloat(float(k1.w) * sk);
                    dv[0] = bfloat(float(v0.x) * sv);
                    dv[1] = bfloat(float(v0.y) * sv);
                    dv[2] = bfloat(float(v0.z) * sv);
                    dv[3] = bfloat(float(v0.w) * sv);
                    dv[4] = bfloat(float(v1.x) * sv);
                    dv[5] = bfloat(float(v1.y) * sv);
                    dv[6] = bfloat(float(v1.z) * sv);
                    dv[7] = bfloat(float(v1.w) * sv);
                } else {
                    *((threadgroup uint4*)dk) = uint4(0);
                    *((threadgroup uint4*)dv) = uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    simdgroup_matrix<bfloat, 8, 8> k0, k1;
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                    simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
                }

                uint c0 = k_base + lane_col;
                uint c1 = k_base + 8u + lane_col;
                float v00 = (c0 < hw) ? s0_acc.thread_elements()[0] : -1e30f;
                float v01 = (c0 + 1u < hw) ? s0_acc.thread_elements()[1] : -1e30f;
                float v10 = (c1 < hw) ? s1_acc.thread_elements()[0] : -1e30f;
                float v11 = (c1 + 1u < hw) ? s1_acc.thread_elements()[1] : -1e30f;

                float rmax = max(max(v00, v01), max(v10, v11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8));
                float m_new = max(m_i, rmax);
                float alpha = fast::exp2(m_i - m_new);

                float p00 = (c0 < hw) ? fast::exp2(v00 - m_new) : 0.0f;
                float p01 = (c0 + 1u < hw) ? fast::exp2(v01 - m_new) : 0.0f;
                float p10 = (c1 < hw) ? fast::exp2(v10 - m_new) : 0.0f;
                float p11 = (c1 + 1u < hw) ? fast::exp2(v11 - m_new) : 0.0f;

                simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
                p0_mat.thread_elements()[0] = bfloat(p00);
                p0_mat.thread_elements()[1] = bfloat(p01);
                p1_mat.thread_elements()[0] = bfloat(p10);
                p1_mat.thread_elements()[1] = bfloat(p11);

                float rsum = (p00 + p01) + (p10 + p11);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 8);
                l_i = l_i * alpha + rsum;
                m_i = m_new;

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    o_mat[dt].thread_elements()[0] *= alpha;
                    o_mat[dt].thread_elements()[1] *= alpha;
                }

                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) {
                        simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        float inv_l = 1.0f / l_i;
        if (qv) {
            ulong dst = ulong(q_frame_base + qr) * 5120ul + ulong(h_idx) * 128ul + ulong(lane_col);
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                Out[dst + dt * 8u] = bfloat16_t(o_mat[dt].thread_elements()[0] * inv_l);
                Out[dst + dt * 8u + 1u] = bfloat16_t(o_mat[dt].thread_elements()[1] * inv_l);
            }
        }
    """,
)

def metal_quant_kv_int8(x):
    b, h, s, d = x.shape
    params = mx.array([s], dtype=mx.uint32)
    return _QUANT_KV_INT8_KERNEL(
        inputs=[x, params],
        grid=(s * 32, h, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, h, s, d), (b, h, s)],
        output_dtypes=[mx.int8, mx.float16],
    )

def metal_fa2_dual_sparse_int8(q, k, v, kr_q, kr_s, vr_q, vr_s, f_gen, hw, f_ref, density=0.20):
    s_gen = q.shape[2]
    s_ref = kr_q.shape[2]
    q_blks = (hw + 63) // 64
    n_kblks = (s_gen + 63) // 64
    min_keep = min(n_kblks, 2 * q_blks + 2)
    k_sel = min(n_kblks, max(min_keep, int(round(n_kblks * density))))
    is_dense = 1 if (density >= 0.999 or k_sel >= n_kblks or n_kblks > 2048) else 0

    if is_dense:
        blk_idx = mx.zeros((1,), dtype=mx.uint32)
    else:
        pq_params = mx.array([s_gen, hw, q_blks, f_gen], dtype=mx.uint32)
        pk_params = mx.array([s_gen, n_kblks], dtype=mx.uint32)
        qp = _POOL_Q64_KERNEL(
            inputs=[q, pq_params],
            grid=(q_blks * 128, f_gen, 40),
            threadgroup=(128, 1, 1),
            output_shapes=[(40, f_gen * q_blks, 128)],
            output_dtypes=[mx.bfloat16],
        )[0]
        kp = _POOL_K64_KERNEL(
            inputs=[k, pk_params],
            grid=(n_kblks * 128, 1, 40),
            threadgroup=(128, 1, 1),
            output_shapes=[(40, n_kblks, 128)],
            output_dtypes=[mx.bfloat16],
        )[0]
        scores = mx.matmul(qp, kp.transpose(0, 2, 1))
        tk_params = mx.array([q_blks, f_gen, n_kblks, k_sel, hw], dtype=mx.uint32)
        blk_idx = _BLOCK_TOPK64_KERNEL(
            inputs=[scores, tk_params],
            grid=(q_blks * 128, f_gen, 40),
            threadgroup=(128, 1, 1),
            output_shapes=[(40, f_gen * q_blks, k_sel)],
            output_dtypes=[mx.uint32],
        )[0]

    fa_params = mx.array([s_gen, s_ref, hw, f_ref, q_blks, f_gen, k_sel, is_dense], dtype=mx.uint32)
    return _FA2_DUAL_SPARSE_INT8_KERNEL(
        inputs=[q, k, v, kr_q, kr_s, vr_q, vr_s, blk_idx, fa_params],
        grid=(q_blks * 256, f_gen, 40),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, s_gen, 5120)],
        output_dtypes=[q.dtype],
    )[0]

_CROSS_ATTN_DUAL_KERNEL = mx.fast.metal_kernel(
    name="wan_cross_attn_dual_q64_k16_v8",
    input_names=["Q", "Kt", "Vt", "Ki", "Vi", "params"],
    output_names=["Out"],
    header=_FA2_HEADER,
    source="""
        uint q_blk = threadgroup_position_in_grid.x;
        uint h_idx = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;

        uint S_q = params[0];
        uint S_t = params[1];
        uint S_i = params[2];
        uint has_img = params[3];

        uint q_start = q_blk * 64u;
        threadgroup bfloat K_sm[16 * 136];
        threadgroup bfloat V_sm[16 * 136];
        constexpr float LOG2E_SCALE = 0.12751743518534824f;

        uint col_v = tid & 15u;
        uint row_b = tid >> 4;
        ulong q_head_off = ulong(h_idx) * ulong(S_q) * 128ul;

        simdgroup_matrix<bfloat, 8, 8> q_mat[16];
        simdgroup_matrix<float, 8, 8> o_mat[16];
        simdgroup_matrix<float, 8, 8> o_tot[16];

        uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
        uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);

        uint qr = q_start + sg_id * 8u + lane_row;
        bool qv = (qr < S_q);
        ulong qbase = q_head_off + ulong(qr) * 128ul + ulong(lane_col);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < 16; ++dt) {
            if (qv) {
                q_mat[dt].thread_elements()[0] = bfloat(float(Q[qbase + dt * 8u]) * LOG2E_SCALE);
                q_mat[dt].thread_elements()[1] = bfloat(float(Q[qbase + dt * 8u + 1u]) * LOG2E_SCALE);
            } else {
                q_mat[dt].thread_elements()[0] = bfloat(0.0f);
                q_mat[dt].thread_elements()[1] = bfloat(0.0f);
            }
            o_mat[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m_i = -1e30f;
        float l_i = 0.0f;
        ulong kt_head_off = ulong(h_idx) * ulong(S_t) * 128ul;
        uint n_t = (S_t + 15u) >> 4;

        for (uint kt_blk = 0; kt_blk < n_t; ++kt_blk) {
            uint k_base = kt_blk << 4;
            uint k_row = k_base + row_b;
            threadgroup uint4* dk = (threadgroup uint4*)(K_sm + row_b * 136u) + col_v;
            threadgroup uint4* dv = (threadgroup uint4*)(V_sm + row_b * 136u) + col_v;
            if (k_row < S_t) {
                ulong off = kt_head_off + ulong(k_row) * 128ul;
                *dk = *((device const uint4*)(Kt + off) + col_v);
                *dv = *((device const uint4*)(Vt + off) + col_v);
            } else {
                *dk = uint4(0);
                *dv = uint4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                simdgroup_matrix<bfloat, 8, 8> k0, k1;
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
            }

            uint c0 = k_base + lane_col;
            uint c1 = k_base + 8u + lane_col;
            float v00 = (c0 < S_t) ? s0_acc.thread_elements()[0] : -1e30f;
            float v01 = (c0 + 1u < S_t) ? s0_acc.thread_elements()[1] : -1e30f;
            float v10 = (c1 < S_t) ? s1_acc.thread_elements()[0] : -1e30f;
            float v11 = (c1 + 1u < S_t) ? s1_acc.thread_elements()[1] : -1e30f;

            float rmax = max(max(v00, v01), max(v10, v11));
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            float m_new = max(m_i, rmax);
            float alpha = fast::exp2(m_i - m_new);

            float p00 = (c0 < S_t) ? fast::exp2(v00 - m_new) : 0.0f;
            float p01 = (c0 + 1u < S_t) ? fast::exp2(v01 - m_new) : 0.0f;
            float p10 = (c1 < S_t) ? fast::exp2(v10 - m_new) : 0.0f;
            float p11 = (c1 + 1u < S_t) ? fast::exp2(v11 - m_new) : 0.0f;

            simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
            p0_mat.thread_elements()[0] = bfloat(p00);
            p0_mat.thread_elements()[1] = bfloat(p01);
            p1_mat.thread_elements()[0] = bfloat(p10);
            p1_mat.thread_elements()[1] = bfloat(p11);

            float rsum = (p00 + p01) + (p10 + p11);
            rsum += simd_shuffle_xor(rsum, 1);
            rsum += simd_shuffle_xor(rsum, 8);
            l_i = l_i * alpha + rsum;
            m_i = m_new;

            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                o_mat[dt].thread_elements()[0] *= alpha;
                o_mat[dt].thread_elements()[1] *= alpha;
            }
            #pragma clang loop unroll(full)
            for (uint dg = 0; dg < 2; ++dg) {
                simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
            }
            #pragma clang loop unroll(full)
            for (uint dg = 0; dg < 2; ++dg) {
                simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float inv_lt = 1.0f / l_i;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < 16; ++dt) {
            o_tot[dt].thread_elements()[0] = o_mat[dt].thread_elements()[0] * inv_lt;
            o_tot[dt].thread_elements()[1] = o_mat[dt].thread_elements()[1] * inv_lt;
            o_mat[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        if (has_img != 0u) {
            m_i = -1e30f;
            l_i = 0.0f;
            ulong ki_head_off = ulong(h_idx) * ulong(S_i) * 128ul;
            uint n_i = (S_i + 15u) >> 4;
            for (uint kt_blk = 0; kt_blk < n_i; ++kt_blk) {
                uint k_base = kt_blk << 4;
                uint k_row = k_base + row_b;
                threadgroup uint4* dk = (threadgroup uint4*)(K_sm + row_b * 136u) + col_v;
                threadgroup uint4* dv = (threadgroup uint4*)(V_sm + row_b * 136u) + col_v;
                if (k_row < S_i) {
                    ulong off = ki_head_off + ulong(k_row) * 128ul;
                    *dk = *((device const uint4*)(Ki + off) + col_v);
                    *dv = *((device const uint4*)(Vi + off) + col_v);
                } else {
                    *dk = uint4(0);
                    *dv = uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> s0_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> s1_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    simdgroup_matrix<bfloat, 8, 8> k0, k1;
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_load(k0, &K_sm[dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_load(k1, &K_sm[8u * 136u + dt * 8u], 136, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_multiply_accumulate(s0_acc, q_mat[dt], k0, s0_acc);
                    simdgroup_multiply_accumulate(s1_acc, q_mat[dt], k1, s1_acc);
                }

                uint c0 = k_base + lane_col;
                uint c1 = k_base + 8u + lane_col;
                float v00 = (c0 < S_i) ? s0_acc.thread_elements()[0] : -1e30f;
                float v01 = (c0 + 1u < S_i) ? s0_acc.thread_elements()[1] : -1e30f;
                float v10 = (c1 < S_i) ? s1_acc.thread_elements()[0] : -1e30f;
                float v11 = (c1 + 1u < S_i) ? s1_acc.thread_elements()[1] : -1e30f;

                float rmax = max(max(v00, v01), max(v10, v11));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8));
                float m_new = max(m_i, rmax);
                float alpha = fast::exp2(m_i - m_new);

                float p00 = (c0 < S_i) ? fast::exp2(v00 - m_new) : 0.0f;
                float p01 = (c0 + 1u < S_i) ? fast::exp2(v01 - m_new) : 0.0f;
                float p10 = (c1 < S_i) ? fast::exp2(v10 - m_new) : 0.0f;
                float p11 = (c1 + 1u < S_i) ? fast::exp2(v11 - m_new) : 0.0f;

                simdgroup_matrix<bfloat, 8, 8> p0_mat, p1_mat;
                p0_mat.thread_elements()[0] = bfloat(p00);
                p0_mat.thread_elements()[1] = bfloat(p01);
                p1_mat.thread_elements()[0] = bfloat(p10);
                p1_mat.thread_elements()[1] = bfloat(p11);

                float rsum = (p00 + p01) + (p10 + p11);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 8);
                l_i = l_i * alpha + rsum;
                m_i = m_new;

                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 16; ++dt) {
                    o_mat[dt].thread_elements()[0] *= alpha;
                    o_mat[dt].thread_elements()[1] *= alpha;
                }
                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) simdgroup_load(v_mat[j], &V_sm[(dg * 8u + j) * 8u], 136);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p0_mat, v_mat[j], o_mat[dg * 8u + j]);
                }
                #pragma clang loop unroll(full)
                for (uint dg = 0; dg < 2; ++dg) {
                    simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) simdgroup_load(v_mat[j], &V_sm[8u * 136u + (dg * 8u + j) * 8u], 136);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) simdgroup_multiply_accumulate(o_mat[dg * 8u + j], p1_mat, v_mat[j], o_mat[dg * 8u + j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float inv_li = 1.0f / l_i;
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                o_tot[dt].thread_elements()[0] += o_mat[dt].thread_elements()[0] * inv_li;
                o_tot[dt].thread_elements()[1] += o_mat[dt].thread_elements()[1] * inv_li;
            }
        }

        if (qv) {
            ulong dst = ulong(qr) * 5120ul + ulong(h_idx) * 128ul + ulong(lane_col);
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 16; ++dt) {
                Out[dst + dt * 8u] = bfloat16_t(o_tot[dt].thread_elements()[0]);
                Out[dst + dt * 8u + 1u] = bfloat16_t(o_tot[dt].thread_elements()[1]);
            }
        }
    """,
)

def metal_cross_attn_dual(q, kt, vt, ki=None, vi=None):
    s_q = q.shape[2]
    s_t = kt.shape[2]
    has_img = 1 if ki is not None else 0
    s_i = ki.shape[2] if has_img else s_t
    ki_in = ki if has_img else kt
    vi_in = vi if has_img else vt
    q_blks = (s_q + 63) // 64
    params = mx.array([s_q, s_t, s_i, has_img], dtype=mx.uint32)
    return _CROSS_ATTN_DUAL_KERNEL(
        inputs=[q, kt, vt, ki_in, vi_in, params],
        grid=(q_blks * 256, 40, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, s_q, 5120)],
        output_dtypes=[q.dtype],
    )[0]
