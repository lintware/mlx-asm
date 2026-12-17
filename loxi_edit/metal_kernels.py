import math
import mlx.core as mx

_ROPE_SRC = """
    uint idx = thread_position_in_grid.x;
    uint S = uint(shape_info[0]);
    uint H = uint(shape_info[1]);
    uint C = uint(shape_info[2]);
    uint total = S * H * C;
    if (idx >= total) return;
    uint pair = idx % C;
    uint sh = idx / C;
    uint s = sh / H;
    uint x_off = idx * 2;
    float xr = float(x[x_off]);
    float xi = float(x[x_off + 1]);
    uint f_off = s * C + pair;
    float fr = freqs_real[f_off];
    float fi = freqs_imag[f_off];
    out[x_off] = T_OUT(xr * fr - xi * fi);
    out[x_off + 1] = T_OUT(xr * fi + xi * fr);
"""

_ROPE_BSHD_TO_BHSD_SRC = """
    uint pair = thread_position_in_grid.x;
    uint s = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    uint S = uint(shape_info[0]);
    uint H = uint(shape_info[1]);
    uint C = uint(shape_info[2]);
    if (pair >= C || s >= S || h >= H) return;
    uint x_off = ((s * H + h) * C + pair) * 2;
    float xr = float(x[x_off]);
    float xi = float(x[x_off + 1]);
    uint f_off = s * C + pair;
    float fr = freqs_real[f_off];
    float fi = freqs_imag[f_off];
    uint out_off = ((h * S + s) * C + pair) * 2;
    out[out_off] = T_OUT(xr * fr - xi * fi);
    out[out_off + 1] = T_OUT(xr * fi + xi * fr);
"""

_ROPE_BHSD_SRC = """
    uint pair = thread_position_in_grid.x;
    uint s = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    uint H = uint(shape_info[0]);
    uint S = uint(shape_info[1]);
    uint C = uint(shape_info[2]);
    if (pair >= C || s >= S || h >= H) return;
    uint x_off = ((h * S + s) * C + pair) * 2;
    float xr = float(x[x_off]);
    float xi = float(x[x_off + 1]);
    uint f_off = s * C + pair;
    float fr = freqs_real[f_off];
    float fi = freqs_imag[f_off];
    out[x_off] = T_OUT(xr * fr - xi * fi);
    out[x_off + 1] = T_OUT(xr * fi + xi * fr);
"""

_ADALN_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint D = uint(meta[0]);
    uint base = row * D;
    float vals[8];
    uint n_el = 0;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float v = float(x[base + i]);
        if (n_el < 8) vals[n_el++] = v;
        sum += v;
    }
    sum = simd_sum(sum);
    threadgroup float scratch[8];
    if (thread_index_in_simdgroup == 0) {
        scratch[simdgroup_index_in_threadgroup] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        float v = (thread_index_in_simdgroup < 8) ? scratch[thread_index_in_simdgroup] : 0.0f;
        v = simd_sum(v);
        if (thread_index_in_simdgroup == 0) {
            scratch[0] = v / float(D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = scratch[0];
    float var_sum = 0.0f;
    if (D <= 2048) {
        for (uint k = 0; k < n_el; ++k) {
            float diff = vals[k] - mean;
            var_sum += diff * diff;
        }
    } else {
        for (uint i = tid; i < D; i += 256) {
            float diff = float(x[base + i]) - mean;
            var_sum += diff * diff;
        }
    }
    var_sum = simd_sum(var_sum);
    if (thread_index_in_simdgroup == 0) {
        scratch[simdgroup_index_in_threadgroup] = var_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        float v = (thread_index_in_simdgroup < 8) ? scratch[thread_index_in_simdgroup] : 0.0f;
        v = simd_sum(v);
        if (thread_index_in_simdgroup == 0) {
            scratch[0] = rsqrt(v / float(D) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = scratch[0];
    if (D <= 2048) {
        uint k = 0;
        for (uint i = tid; i < D; i += 256) {
            float norm_v = (vals[k++] - mean) * inv_std;
            float mod_v = norm_v * (1.0f + scale[i]) + shift[i];
            out[base + i] = T_OUT(mod_v);
        }
    } else {
        for (uint i = tid; i < D; i += 256) {
            float norm_v = (float(x[base + i]) - mean) * inv_std;
            float mod_v = norm_v * (1.0f + scale[i]) + shift[i];
            out[base + i] = T_OUT(mod_v);
        }
    }
"""

_FUSED_GATED_RES_LN_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint D = uint(meta[0]);
    uint base = row * D;
    float vals[8];
    uint n_el = 0;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float xv = float(x[base + i]) + float(y[base + i]) * gate[i];
        x_out[base + i] = xv;
        vals[n_el++] = xv;
        sum += xv;
    }
    sum = simd_sum(sum);
    threadgroup float scratch[8];
    if (thread_index_in_simdgroup == 0) {
        scratch[simdgroup_index_in_threadgroup] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        float v = (thread_index_in_simdgroup < 8) ? scratch[thread_index_in_simdgroup] : 0.0f;
        v = simd_sum(v);
        if (thread_index_in_simdgroup == 0) {
            scratch[0] = v / float(D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = scratch[0];
    float var_sum = 0.0f;
    for (uint k = 0; k < n_el; ++k) {
        float diff = vals[k] - mean;
        var_sum += diff * diff;
    }
    var_sum = simd_sum(var_sum);
    if (thread_index_in_simdgroup == 0) {
        scratch[simdgroup_index_in_threadgroup] = var_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        float v = (thread_index_in_simdgroup < 8) ? scratch[thread_index_in_simdgroup] : 0.0f;
        v = simd_sum(v);
        if (thread_index_in_simdgroup == 0) {
            scratch[0] = rsqrt(v / float(D) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = scratch[0];
    uint k = 0;
    for (uint i = tid; i < D; i += 256) {
        float norm_v = (vals[k++] - mean) * inv_std;
        norm_out[base + i] = T_OUT(norm_v * float(w[i]) + float(b[i]));
    }
"""

_FUSED_RES_ADALN_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint D = uint(meta[0]);
    uint base = row * D;
    float vals[8];
    uint n_el = 0;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float xv = float(x[base + i]) + float(y[base + i]);
        x_out[base + i] = xv;
        vals[n_el++] = xv;
        sum += xv;
    }
    sum = simd_sum(sum);
    threadgroup float scratch[8];
    if (thread_index_in_simdgroup == 0) {
        scratch[simdgroup_index_in_threadgroup] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        float v = (thread_index_in_simdgroup < 8) ? scratch[thread_index_in_simdgroup] : 0.0f;
        v = simd_sum(v);
        if (thread_index_in_simdgroup == 0) {
            scratch[0] = v / float(D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = scratch[0];
    float var_sum = 0.0f;
    for (uint k = 0; k < n_el; ++k) {
        float diff = vals[k] - mean;
        var_sum += diff * diff;
    }
    var_sum = simd_sum(var_sum);
    if (thread_index_in_simdgroup == 0) {
        scratch[simdgroup_index_in_threadgroup] = var_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup == 0) {
        float v = (thread_index_in_simdgroup < 8) ? scratch[thread_index_in_simdgroup] : 0.0f;
        v = simd_sum(v);
        if (thread_index_in_simdgroup == 0) {
            scratch[0] = rsqrt(v / float(D) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = scratch[0];
    uint k = 0;
    for (uint i = tid; i < D; i += 256) {
        float norm_v = (vals[k++] - mean) * inv_std;
        mod_out[base + i] = T_OUT(norm_v * (1.0f + scale[i]) + shift[i]);
    }
"""

_GATED_RES_SRC = """
    uint d = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint D = uint(meta[1]);
    if (d >= D) return;
    uint idx = row * D + d;
    out[idx] = float(x[idx]) + float(y[idx]) * gate[d];
"""

_VAE_RMS_SILU_SRC = """
    uint gid = thread_position_in_grid.x;
    uint row = gid / 32;
    uint lane = gid % 32;
    uint N = uint(meta[0]);
    uint C = uint(meta[1]);
    if (row >= N) return;
    uint base = row * C;
    float vals[16];
    uint k = 0;
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32) {
        float v = float(x[base + c]);
        if (k < 16) vals[k++] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv = rsqrt(max(ss, 1e-24f)) * sqrt(float(C));
    if (C <= 512) {
        k = 0;
        for (uint c = lane; c < C; c += 32) {
            float v = vals[k++] * inv * float(gamma[c]);
            float s = v / (1.0f + fast::exp(-v));
            out[base + c] = T(s);
        }
    } else {
        for (uint c = lane; c < C; c += 32) {
            float v = float(x[base + c]) * inv * float(gamma[c]);
            float s = v / (1.0f + fast::exp(-v));
            out[base + c] = T(s);
        }
    }
"""

_VAE_RMS_SRC = """
    uint gid = thread_position_in_grid.x;
    uint row = gid / 32;
    uint lane = gid % 32;
    uint N = uint(meta[0]);
    uint C = uint(meta[1]);
    if (row >= N) return;
    uint base = row * C;
    float vals[16];
    uint k = 0;
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32) {
        float v = float(x[base + c]);
        if (k < 16) vals[k++] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv = rsqrt(max(ss, 1e-24f)) * sqrt(float(C));
    if (C <= 512) {
        k = 0;
        for (uint c = lane; c < C; c += 32) {
            out[base + c] = T(vals[k++] * inv * float(gamma[c]));
        }
    } else {
        for (uint c = lane; c < C; c += 32) {
            out[base + c] = T(float(x[base + c]) * inv * float(gamma[c]));
        }
    }
"""

_SLA_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_SLA_FLASH_SRC = """
    uint q_blk = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint sg_q = sg >> 1;
    uint sg_d = sg & 1;

    uint Lq = uint(meta[0]);
    uint Lk = uint(meta[1]);
    uint topk = uint(meta[2]);
    uint Lk_pad = uint(meta[3]);
    uint Lq_pad = uint(meta[4]);
    float scale = scale_buf[0] * 1.4426950408889634f;

    threadgroup T Ps[32 * 64];
    threadgroup float m_row[32];
    threadgroup float l_row[32];
    threadgroup float alpha_row[32];

    uint q_row_base = q_blk * 32;
    uint q_head_off = h * Lq_pad * 128;
    uint o_head_off = h * Lq * 128;
    uint kv_head_off = h * Lk_pad * 128;

    if (tid < 32) {
        m_row[tid] = -1e30f;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 Oacc[8];
    for (uint t = 0; t < 8; ++t) {
        Oacc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint nq = (Lq + 31) / 32;
    uint lut_base = (h * nq + q_blk) * topk;
    uint sg_q_off = sg_q * 8;
    uint my_r = ((lane >> 1) & 3) + ((lane >> 4) << 2);
    uint d_off = sg_d * 64;
    const device T* Qptr = Q + q_head_off + (q_row_base + sg_q_off) * 128;

    for (uint bi = 0; bi < topk; bi += 2) {
        bool has1 = (bi + 1) < topk;
        uint kb0 = uint(lut[lut_base + bi]);
        uint kb1 = has1 ? uint(lut[lut_base + bi + 1]) : kb0;
        uint k_base0 = kb0 * 32;
        uint k_base1 = kb1 * 32;

        uint my_k_base = (sg_d == 0) ? k_base0 : k_base1;
        simdgroup_matrix<T, 8, 8> acc0 = make_filled_simdgroup_matrix<T, 8, 8>(T(0.0f));
        simdgroup_matrix<T, 8, 8> acc1 = make_filled_simdgroup_matrix<T, 8, 8>(T(0.0f));
        simdgroup_matrix<T, 8, 8> acc2 = make_filled_simdgroup_matrix<T, 8, 8>(T(0.0f));
        simdgroup_matrix<T, 8, 8> acc3 = make_filled_simdgroup_matrix<T, 8, 8>(T(0.0f));
        const device T* Kp0 = K + kv_head_off + (my_k_base + 0) * 128;
        const device T* Kp1 = K + kv_head_off + (my_k_base + 8) * 128;
        const device T* Kp2 = K + kv_head_off + (my_k_base + 16) * 128;
        const device T* Kp3 = K + kv_head_off + (my_k_base + 24) * 128;
        for (uint dt = 0; dt < 16; ++dt) {
            simdgroup_matrix<T, 8, 8> qm, km0, km1, km2, km3;
            simdgroup_load(qm, Qptr + dt * 8, 128);
            simdgroup_load(km0, Kp0 + dt * 8, 128, ulong2(0, 0), true);
            simdgroup_load(km1, Kp1 + dt * 8, 128, ulong2(0, 0), true);
            simdgroup_load(km2, Kp2 + dt * 8, 128, ulong2(0, 0), true);
            simdgroup_load(km3, Kp3 + dt * 8, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, qm, km0, acc0);
            simdgroup_multiply_accumulate(acc1, qm, km1, acc1);
            simdgroup_multiply_accumulate(acc2, qm, km2, acc2);
            simdgroup_multiply_accumulate(acc3, qm, km3, acc3);
        }
        uint col_off = sg_d * 32;
        simdgroup_store(acc0, Ps + sg_q_off * 64 + col_off + 0, 64);
        simdgroup_store(acc1, Ps + sg_q_off * 64 + col_off + 8, 64);
        simdgroup_store(acc2, Ps + sg_q_off * 64 + col_off + 16, 64);
        simdgroup_store(acc3, Ps + sg_q_off * 64 + col_off + 24, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < 32; r += 8) {
            float v0 = float(Ps[r * 64 + lane]) * scale;
            if (k_base0 + lane >= Lk) v0 = -1e30f;
            float v1 = has1 ? (float(Ps[r * 64 + 32 + lane]) * scale) : -1e30f;
            if (!has1 || (k_base1 + lane >= Lk)) v1 = -1e30f;
            float rm = simd_max(max(v0, v1));
            float m_old = m_row[r];
            float m_new = max(m_old, rm);
            float p0 = fast::exp2(v0 - m_new);
            float p1 = has1 ? fast::exp2(v1 - m_new) : 0.0f;
            float rs = simd_sum(p0 + p1);
            float alpha = fast::exp2(m_old - m_new);
            if (lane == 0) {
                m_row[r] = m_new;
                l_row[r] = l_row[r] * alpha + rs;
                alpha_row[r] = alpha;
            }
            Ps[r * 64 + lane] = T(p0);
            Ps[r * 64 + 32 + lane] = T(p1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a_val = alpha_row[sg_q_off + my_r];
        for (uint vt = 0; vt < 8; ++vt) {
            Oacc[vt].thread_elements()[0] *= a_val;
            Oacc[vt].thread_elements()[1] *= a_val;
        }

        const device T* Vp0 = V + kv_head_off + k_base0 * 128 + d_off;
        for (uint kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<T, 8, 8> pm;
            simdgroup_load(pm, Ps + sg_q_off * 64 + kt * 8, 64);
            const device T* Vrow = Vp0 + (kt * 8) * 128;
            for (uint vt = 0; vt < 8; ++vt) {
                simdgroup_matrix<T, 8, 8> vm;
                simdgroup_load(vm, Vrow + vt * 8, 128);
                simdgroup_multiply_accumulate(Oacc[vt], pm, vm, Oacc[vt]);
            }
        }
        if (has1) {
            const device T* Vp1 = V + kv_head_off + k_base1 * 128 + d_off;
            for (uint kt = 0; kt < 4; ++kt) {
                simdgroup_matrix<T, 8, 8> pm;
                simdgroup_load(pm, Ps + sg_q_off * 64 + 32 + kt * 8, 64);
                const device T* Vrow = Vp1 + (kt * 8) * 128;
                for (uint vt = 0; vt < 8; ++vt) {
                    simdgroup_matrix<T, 8, 8> vm;
                    simdgroup_load(vm, Vrow + vt * 8, 128);
                    simdgroup_multiply_accumulate(Oacc[vt], pm, vm, Oacc[vt]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / max(l_row[sg_q_off + my_r], 1e-12f);
    threadgroup float* Otmp = (threadgroup float*)Ps;
    for (uint vt = 0; vt < 8; ++vt) {
        Oacc[vt].thread_elements()[0] *= inv_l;
        Oacc[vt].thread_elements()[1] *= inv_l;
        simdgroup_store(Oacc[vt], Otmp + sg * 64, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0; step < 2; ++step) {
            uint idx = lane + step * 32;
            uint r = idx >> 3;
            uint c = idx & 7;
            uint gr = q_row_base + sg_q_off + r;
            if (gr < Lq) {
                O[o_head_off + gr * 128 + d_off + vt * 8 + c] = T(Otmp[sg * 64 + idx]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_ROPE_KERNEL = None
_ROPE_BSHD_TO_BHSD_KERNEL = None
_ROPE_BHSD_KERNEL = None
_ADALN_KERNEL = None
_FUSED_GATED_RES_LN_KERNEL = None
_FUSED_RES_ADALN_KERNEL = None
_GATED_RES_KERNEL = None
_VAE_RMS_SILU_KERNEL = None
_VAE_RMS_KERNEL = None
_SLA_FLASH_KERNEL = None

_U32_META_CACHE = {}
_F32_SCALAR_CACHE = {}


def _u32_meta(*vals):
    arr = _U32_META_CACHE.get(vals)
    if arr is None:
        arr = mx.array(list(vals), dtype=mx.uint32)
        mx.eval(arr)
        _U32_META_CACHE[vals] = arr
    return arr


def _f32_scalar(val):
    arr = _F32_SCALAR_CACHE.get(val)
    if arr is None:
        arr = mx.array([val], dtype=mx.float32)
        mx.eval(arr)
        _F32_SCALAR_CACHE[val] = arr
    return arr


def _get_rope_kernel():
    global _ROPE_KERNEL
    if _ROPE_KERNEL is None:
        _ROPE_KERNEL = mx.fast.metal_kernel(
            name="loxi_rope_interleaved",
            input_names=["x", "freqs_real", "freqs_imag", "shape_info"],
            output_names=["out"],
            source=_ROPE_SRC,
        )
    return _ROPE_KERNEL


def _get_rope_bshd_to_bhsd_kernel():
    global _ROPE_BSHD_TO_BHSD_KERNEL
    if _ROPE_BSHD_TO_BHSD_KERNEL is None:
        _ROPE_BSHD_TO_BHSD_KERNEL = mx.fast.metal_kernel(
            name="loxi_rope_bshd_to_bhsd",
            input_names=["x", "freqs_real", "freqs_imag", "shape_info"],
            output_names=["out"],
            source=_ROPE_BSHD_TO_BHSD_SRC,
        )
    return _ROPE_BSHD_TO_BHSD_KERNEL


def _get_rope_bhsd_kernel():
    global _ROPE_BHSD_KERNEL
    if _ROPE_BHSD_KERNEL is None:
        _ROPE_BHSD_KERNEL = mx.fast.metal_kernel(
            name="loxi_rope_bhsd",
            input_names=["x", "freqs_real", "freqs_imag", "shape_info"],
            output_names=["out"],
            source=_ROPE_BHSD_SRC,
        )
    return _ROPE_BHSD_KERNEL


def _get_adaln_kernel():
    global _ADALN_KERNEL
    if _ADALN_KERNEL is None:
        _ADALN_KERNEL = mx.fast.metal_kernel(
            name="loxi_adaln_modulate",
            input_names=["x", "shift", "scale", "eps", "meta"],
            output_names=["out"],
            source=_ADALN_SRC,
        )
    return _ADALN_KERNEL


def _get_fused_gated_res_ln_kernel():
    global _FUSED_GATED_RES_LN_KERNEL
    if _FUSED_GATED_RES_LN_KERNEL is None:
        _FUSED_GATED_RES_LN_KERNEL = mx.fast.metal_kernel(
            name="loxi_fused_gated_res_ln",
            input_names=["x", "y", "gate", "w", "b", "eps", "meta"],
            output_names=["x_out", "norm_out"],
            source=_FUSED_GATED_RES_LN_SRC,
        )
    return _FUSED_GATED_RES_LN_KERNEL


def _get_fused_res_adaln_kernel():
    global _FUSED_RES_ADALN_KERNEL
    if _FUSED_RES_ADALN_KERNEL is None:
        _FUSED_RES_ADALN_KERNEL = mx.fast.metal_kernel(
            name="loxi_fused_res_adaln",
            input_names=["x", "y", "shift", "scale", "eps", "meta"],
            output_names=["x_out", "mod_out"],
            source=_FUSED_RES_ADALN_SRC,
        )
    return _FUSED_RES_ADALN_KERNEL


def _get_gated_res_kernel():
    global _GATED_RES_KERNEL
    if _GATED_RES_KERNEL is None:
        _GATED_RES_KERNEL = mx.fast.metal_kernel(
            name="loxi_gated_residual",
            input_names=["x", "y", "gate", "meta"],
            output_names=["out"],
            source=_GATED_RES_SRC,
        )
    return _GATED_RES_KERNEL


def _get_vae_rms_silu_kernel():
    global _VAE_RMS_SILU_KERNEL
    if _VAE_RMS_SILU_KERNEL is None:
        _VAE_RMS_SILU_KERNEL = mx.fast.metal_kernel(
            name="loxi_vae_rmsnorm_silu",
            input_names=["x", "gamma", "meta"],
            output_names=["out"],
            source=_VAE_RMS_SILU_SRC,
        )
    return _VAE_RMS_SILU_KERNEL


def _get_vae_rms_kernel():
    global _VAE_RMS_KERNEL
    if _VAE_RMS_KERNEL is None:
        _VAE_RMS_KERNEL = mx.fast.metal_kernel(
            name="loxi_vae_rmsnorm",
            input_names=["x", "gamma", "meta"],
            output_names=["out"],
            source=_VAE_RMS_SRC,
        )
    return _VAE_RMS_KERNEL


def _get_sla_flash_kernel():
    global _SLA_FLASH_KERNEL
    if _SLA_FLASH_KERNEL is None:
        _SLA_FLASH_KERNEL = mx.fast.metal_kernel(
            name="loxi_sla_flash_attn_32x32",
            input_names=["Q", "K", "V", "lut", "meta", "scale_buf"],
            output_names=["O"],
            source=_SLA_FLASH_SRC,
            header=_SLA_HEADER,
        )
    return _SLA_FLASH_KERNEL


def rope_apply_metal(x, freqs_real, freqs_imag, out_dtype=None):
    b, s, h, d = x.shape
    c = d // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    total = s * h * c
    shape_info = mx.array([s, h, c], dtype=mx.uint32)
    kernel = _get_rope_kernel()
    return kernel(
        inputs=[x, freqs_real, freqs_imag, shape_info],
        template=[("T_OUT", target_dtype)],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, s, h, d)],
        output_dtypes=[target_dtype],
    )[0]


def rope_bshd_to_bhsd_metal(x, freqs_real, freqs_imag, out_dtype=None):
    x = mx.contiguous(x)
    b, s, h, d = x.shape
    c = d // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    shape_info = _u32_meta(s, h, c)
    kernel = _get_rope_bshd_to_bhsd_kernel()
    return kernel(
        inputs=[x, freqs_real, freqs_imag, shape_info],
        template=[("T_OUT", target_dtype)],
        grid=(c, s, h),
        threadgroup=(min(c, 64), 4, 1),
        output_shapes=[(b, h, s, d)],
        output_dtypes=[target_dtype],
    )[0]


def rope_bhsd_metal(x, freqs_real, freqs_imag, out_dtype=None):
    x = mx.contiguous(x)
    b, h, s, d = x.shape
    c = d // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    shape_info = _u32_meta(h, s, c)
    kernel = _get_rope_bhsd_kernel()
    return kernel(
        inputs=[x, freqs_real, freqs_imag, shape_info],
        template=[("T_OUT", target_dtype)],
        grid=(c, s, h),
        threadgroup=(min(c, 64), 4, 1),
        output_shapes=[(b, h, s, d)],
        output_dtypes=[target_dtype],
    )[0]


def rope_apply_mlx(x, freqs_real, freqs_imag, out_dtype=None):
    b, s, h, d = x.shape
    c = d // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    xf = x.astype(mx.float32).reshape(b, s, h, c, 2)
    xr = xf[..., 0]
    xi = xf[..., 1]
    fr = freqs_real.reshape(1, s, 1, c)
    fi = freqs_imag.reshape(1, s, 1, c)
    or_ = xr * fr - xi * fi
    oi_ = xr * fi + xi * fr
    out = mx.stack([or_, oi_], axis=-1).reshape(b, s, h, d)
    return out.astype(target_dtype)


def rope_bhsd_mlx(x, freqs_real, freqs_imag, out_dtype=None):
    b, h, s, d = x.shape
    c = d // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    xf = x.astype(mx.float32).reshape(b, h, s, c, 2)
    xr = xf[..., 0]
    xi = xf[..., 1]
    fr = freqs_real.reshape(1, 1, s, c)
    fi = freqs_imag.reshape(1, 1, s, c)
    or_ = xr * fr - xi * fi
    oi_ = xr * fi + xi * fr
    out = mx.stack([or_, oi_], axis=-1).reshape(b, h, s, d)
    return out.astype(target_dtype)


def adaln_modulate_metal(x, shift, scale, eps=1e-6, out_dtype=mx.bfloat16):
    b, l, d = x.shape
    rows = b * l
    eps_arr = _f32_scalar(eps)
    meta = _u32_meta(d)
    kernel = _get_adaln_kernel()
    return kernel(
        inputs=[x, shift.reshape(d), scale.reshape(d), eps_arr, meta],
        template=[("T_OUT", out_dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, l, d)],
        output_dtypes=[out_dtype],
    )[0]


def fused_gated_res_layernorm_metal(x, y, gate, weight, bias, eps=1e-6, out_dtype=mx.bfloat16):
    b, l, d = x.shape
    rows = b * l
    eps_arr = _f32_scalar(eps)
    meta = _u32_meta(d)
    kernel = _get_fused_gated_res_ln_kernel()
    return kernel(
        inputs=[x, y, gate.reshape(d), weight, bias, eps_arr, meta],
        template=[("T_OUT", out_dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, l, d), (b, l, d)],
        output_dtypes=[mx.float32, out_dtype],
    )


def fused_res_adaln_metal(x, y, shift, scale, eps=1e-6, out_dtype=mx.bfloat16):
    b, l, d = x.shape
    rows = b * l
    eps_arr = _f32_scalar(eps)
    meta = _u32_meta(d)
    kernel = _get_fused_res_adaln_kernel()
    return kernel(
        inputs=[x, y, shift.reshape(d), scale.reshape(d), eps_arr, meta],
        template=[("T_OUT", out_dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, l, d), (b, l, d)],
        output_dtypes=[mx.float32, out_dtype],
    )


def adaln_modulate_mlx(x, shift, scale, eps=1e-6, out_dtype=mx.bfloat16):
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    norm = (xf - mean) * mx.rsqrt(var + eps)
    return (norm * (1.0 + scale) + shift).astype(out_dtype)


def gated_residual_metal(x, y, gate):
    b, l, d = x.shape
    rows = b * l
    total = rows * d
    meta = _u32_meta(total, d)
    kernel = _get_gated_res_kernel()
    return kernel(
        inputs=[x, y, gate.reshape(d), meta],
        grid=(d, rows, 1),
        threadgroup=(min(d, 256), 1, 1),
        output_shapes=[(b, l, d)],
        output_dtypes=[mx.float32],
    )[0]


def vae_rmsnorm_silu_metal(x, gamma):
    orig_shape = x.shape
    c = orig_shape[-1]
    n = 1
    for dim in orig_shape[:-1]:
        n *= dim
    meta = _u32_meta(n, c)
    kernel = _get_vae_rms_silu_kernel()
    return kernel(
        inputs=[x, gamma.reshape(c), meta],
        template=[("T", x.dtype)],
        grid=(n * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[x.dtype],
    )[0]


def vae_rmsnorm_metal(x, gamma):
    orig_shape = x.shape
    c = orig_shape[-1]
    n = 1
    for dim in orig_shape[:-1]:
        n *= dim
    meta = _u32_meta(n, c)
    kernel = _get_vae_rms_kernel()
    return kernel(
        inputs=[x, gamma.reshape(c), meta],
        template=[("T", x.dtype)],
        grid=(n * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[x.dtype],
    )[0]


_SLA_META_CACHE = {}
_SLA_SCALE_CACHE = {}
_SLA_SINK_CACHE = {}


def sla_flash_attn_metal(q, k, v, n_ref_tokens, topk_ratio=0.15):
    b, h, lq, d = q.shape
    lk = k.shape[2]
    blk = 32
    nq = (lq + blk - 1) // blk
    nk = (lk + blk - 1) // blk
    n_sink = min((n_ref_tokens + blk - 1) // blk, nk)
    n_rest = nk - n_sink
    topk_rest = max(1, min(n_rest, int(topk_ratio * n_rest))) if n_rest > 0 else 0
    topk = n_sink + topk_rest
    if topk >= nk or d != 128 or b != 1 or q.dtype not in (mx.bfloat16, mx.float16):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d))

    lq_pad = nq * blk
    lk_pad = nk * blk
    pad_q = lq_pad - lq
    pad_k = lk_pad - lk
    qp = mx.pad(q, [(0, 0), (0, 0), (0, pad_q), (0, 0)]) if pad_q > 0 else mx.contiguous(q)
    kp = mx.pad(k, [(0, 0), (0, 0), (0, pad_k), (0, 0)]) if pad_k > 0 else mx.contiguous(k)
    vp = mx.pad(v, [(0, 0), (0, 0), (0, pad_k), (0, 0)]) if pad_k > 0 else mx.contiguous(v)

    q_pool = mx.mean(qp.reshape(1, h, nq, blk, d), axis=3)
    k_pool = mx.mean(kp.reshape(1, h, nk, blk, d), axis=3)
    k_pool = k_pool - mx.mean(k_pool, axis=2, keepdims=True)
    scores = mx.matmul(q_pool, k_pool.transpose(0, 1, 3, 2))[0]

    rest = scores[:, :, n_sink:]
    idx_rest = mx.argpartition(-rest, kth=topk_rest - 1, axis=-1)[:, :, :topk_rest].astype(mx.uint32) + n_sink
    if n_sink > 0:
        sink_key = (h, nq, n_sink)
        sink = _SLA_SINK_CACHE.get(sink_key)
        if sink is None:
            sink = mx.broadcast_to(mx.arange(n_sink, dtype=mx.uint32)[None, None, :], (h, nq, n_sink))
            mx.eval(sink)
            _SLA_SINK_CACHE[sink_key] = sink
        lut = mx.concatenate([sink, idx_rest], axis=-1)
    else:
        lut = idx_rest

    meta_key = (lq, lk, topk, lk_pad, lq_pad)
    meta = _SLA_META_CACHE.get(meta_key)
    if meta is None:
        meta = mx.array([lq, lk, topk, lk_pad, lq_pad], dtype=mx.uint32)
        mx.eval(meta)
        _SLA_META_CACHE[meta_key] = meta
    scale_buf = _SLA_SCALE_CACHE.get(d)
    if scale_buf is None:
        scale_buf = mx.array([1.0 / math.sqrt(d)], dtype=mx.float32)
        mx.eval(scale_buf)
        _SLA_SCALE_CACHE[d] = scale_buf
    kernel = _get_sla_flash_kernel()
    return kernel(
        inputs=[qp, kp, vp, lut, meta, scale_buf],
        template=[("T", q.dtype)],
        grid=(nq * 256, h, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, h, lq, d)],
        output_dtypes=[q.dtype],
    )[0]
