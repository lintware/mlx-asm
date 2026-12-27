import mlx.core as mx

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


_LN_F32_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint D = uint(meta[0]);
    uint base = row * D;
    float vals[8];
    uint n_el = 0;
    float s1 = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = float(x[base + i]);
        if (n_el < 8u) vals[n_el++] = v;
        s1 += v;
    }
    s1 = simd_sum(s1);
    threadgroup float scratch1[8];
    threadgroup float scratch2[8];
    if (simd_lane == 0u) {
        scratch1[simd_id] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? scratch1[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0u) {
            scratch1[0] = v / float(D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = scratch1[0];
    float s2 = 0.0f;
    if (D <= 2048u) {
        for (uint k = 0u; k < n_el; ++k) {
            float d = vals[k] - mean;
            s2 += d * d;
        }
    } else {
        for (uint i = tid; i < D; i += 256u) {
            float d = float(x[base + i]) - mean;
            s2 += d * d;
        }
    }
    s2 = simd_sum(s2);
    if (simd_lane == 0u) {
        scratch2[simd_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? scratch2[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0u) {
            scratch2[0] = rsqrt(v / float(D) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = scratch2[0];
    if (D <= 2048u) {
        uint k = 0u;
        for (uint i = tid; i < D; i += 256u) {
            float nv = (vals[k++] - mean) * inv_std;
            out[base + i] = T_OUT(nv * float(w[i]) + float(b[i]));
        }
    } else {
        for (uint i = tid; i < D; i += 256u) {
            float nv = (float(x[base + i]) - mean) * inv_std;
            out[base + i] = T_OUT(nv * float(w[i]) + float(b[i]));
        }
    }
"""

_RES_LN_F32_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint D = uint(meta[0]);
    uint base = row * D;
    float vals[8];
    uint n_el = 0;
    float s1 = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float xv = float(x[base + i]) + float(y[base + i]);
        x_out[base + i] = xv;
        if (n_el < 8u) vals[n_el++] = xv;
        s1 += xv;
    }
    s1 = simd_sum(s1);
    threadgroup float scratch1[8];
    threadgroup float scratch2[8];
    if (simd_lane == 0u) {
        scratch1[simd_id] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? scratch1[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0u) {
            scratch1[0] = v / float(D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = scratch1[0];
    float s2 = 0.0f;
    for (uint k = 0u; k < n_el; ++k) {
        float d = vals[k] - mean;
        s2 += d * d;
    }
    s2 = simd_sum(s2);
    if (simd_lane == 0u) {
        scratch2[simd_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? scratch2[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0u) {
            scratch2[0] = rsqrt(v / float(D) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = scratch2[0];
    uint k = 0u;
    for (uint i = tid; i < D; i += 256u) {
        float nv = (vals[k++] - mean) * inv_std;
        ln_out[base + i] = T_OUT(nv * float(w[i]) + float(b[i]));
    }
"""

_RES_LN_HALF_BIAS_F32_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint D = uint(meta[0]);
    uint half_rows = uint(meta[1]);
    uint base = row * D;
    bool is_cond = (row >= half_rows);
    uint y_base = is_cond ? ((row - half_rows) * D) : 0u;
    float vals[8];
    uint n_el = 0;
    float s1 = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float add_v = is_cond ? float(y_cond[y_base + i]) : float(bias_uncond[i]);
        float xv = float(x[base + i]) + add_v;
        x_out[base + i] = xv;
        if (n_el < 8u) vals[n_el++] = xv;
        s1 += xv;
    }
    s1 = simd_sum(s1);
    threadgroup float scratch1[8];
    threadgroup float scratch2[8];
    if (simd_lane == 0u) {
        scratch1[simd_id] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? scratch1[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0u) {
            scratch1[0] = v / float(D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = scratch1[0];
    float s2 = 0.0f;
    for (uint k = 0u; k < n_el; ++k) {
        float d = vals[k] - mean;
        s2 += d * d;
    }
    s2 = simd_sum(s2);
    if (simd_lane == 0u) {
        scratch2[simd_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? scratch2[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0u) {
            scratch2[0] = rsqrt(v / float(D) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = scratch2[0];
    uint k = 0u;
    for (uint i = tid; i < D; i += 256u) {
        float nv = (vals[k++] - mean) * inv_std;
        ln_out[base + i] = T_OUT(nv * float(w[i]) + float(b[i]));
    }
"""

_CONCAT_CAST_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint D = uint(meta[0]);
    ulong in_base = ulong(row) * ulong(D);
    ulong out_base = ulong(row) * ulong(2u * D);
    for (uint i = tid; i < D; i += 256u) {
        out[out_base + i] = T_OUT(a[in_base + i]);
        out[out_base + D + i] = T_OUT(b[in_base + i]);
    }
"""

_QKV_RMSNORM_ROPE_TRANSPOSE_SRC = """
    uint n = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    uint N = uint(meta[0]);
    uint H = uint(meta[1]);
    uint D = uint(meta[2]);
    uint stride_row = 3u * H * D;
    ulong row_base = (ulong(b) * ulong(N) + ulong(n)) * ulong(stride_row);
    ulong q_in = row_base + ulong(h * D);
    ulong k_in = row_base + ulong(H * D + h * D);
    ulong v_in = row_base + ulong(2u * H * D + h * D);
    ulong out_base = ((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(n)) * ulong(D);
    ulong rope_base = (ulong(b) * ulong(N) + ulong(n)) * ulong(D);

    float q0[2], q1[2], k0[2], k1[2];
    float q_ss = 0.0f;
    float k_ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint p = lane + i * 32u;
        uint d0 = p * 2u;
        float qa = float(qkv[q_in + d0]);
        float qb = float(qkv[q_in + d0 + 1u]);
        float ka = float(qkv[k_in + d0]);
        float kb = float(qkv[k_in + d0 + 1u]);
        q0[i] = qa;
        q1[i] = qb;
        k0[i] = ka;
        k1[i] = kb;
        q_ss += qa * qa + qb * qb;
        k_ss += ka * ka + kb * kb;
        v_out[out_base + d0] = T_OUT(qkv[v_in + d0]);
        v_out[out_base + d0 + 1u] = T_OUT(qkv[v_in + d0 + 1u]);
    }
    q_ss = simd_sum(q_ss);
    k_ss = simd_sum(k_ss);
    float q_inv = rsqrt(q_ss / float(D) + eps[0]);
    float k_inv = rsqrt(k_ss / float(D) + eps[0]);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint p = lane + i * 32u;
        uint d0 = p * 2u;
        float qa = q0[i] * q_inv * float(wq[d0]);
        float qb = q1[i] * q_inv * float(wq[d0 + 1u]);
        float ka = k0[i] * k_inv * float(wk[d0]);
        float kb = k1[i] * k_inv * float(wk[d0 + 1u]);
        float c = cos_tab[rope_base + d0];
        float s = sin_tab[rope_base + d0];
        q_out[out_base + d0] = T_OUT(qa * c - qb * s);
        q_out[out_base + d0 + 1u] = T_OUT(qb * c + qa * s);
        k_out[out_base + d0] = T_OUT(ka * c - kb * s);
        k_out[out_base + d0 + 1u] = T_OUT(kb * c + ka * s);
    }
"""

_QKV_RMSNORM_TRANSPOSE_SRC = """
    uint n = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    uint N = uint(meta[0]);
    uint H = uint(meta[1]);
    uint D = uint(meta[2]);
    uint stride_row = 3u * H * D;
    ulong row_base = (ulong(b) * ulong(N) + ulong(n)) * ulong(stride_row);
    ulong q_in = row_base + ulong(h * D);
    ulong k_in = row_base + ulong(H * D + h * D);
    ulong v_in = row_base + ulong(2u * H * D + h * D);
    ulong out_base = ((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(n)) * ulong(D);

    float qv[4], kv[4];
    float q_ss = 0.0f;
    float k_ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        float qx = float(qkv[q_in + d]);
        float kx = float(qkv[k_in + d]);
        qv[i] = qx;
        kv[i] = kx;
        q_ss += qx * qx;
        k_ss += kx * kx;
        v_out[out_base + d] = T_OUT(qkv[v_in + d]);
    }
    q_ss = simd_sum(q_ss);
    k_ss = simd_sum(k_ss);
    float q_inv = rsqrt(q_ss / float(D) + eps[0]);
    float k_inv = rsqrt(k_ss / float(D) + eps[0]);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        q_out[out_base + d] = T_OUT(qv[i] * q_inv * float(wq[d]));
        k_out[out_base + d] = T_OUT(kv[i] * k_inv * float(wk[d]));
    }
"""

_HEAD_RMSNORM_TRANSPOSE_SRC = """
    uint n = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    uint N = uint(meta[0]);
    uint H = uint(meta[1]);
    uint D = uint(meta[2]);
    ulong in_base = ((ulong(b) * ulong(N) + ulong(n)) * ulong(H) + ulong(h)) * ulong(D);
    ulong out_base = ((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(n)) * ulong(D);

    float vals[4];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        float vx = float(x[in_base + d]);
        vals[i] = vx;
        ss += vx * vx;
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(D) + eps[0]);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        out[out_base + d] = T_OUT(vals[i] * inv * float(w[d]));
    }
"""

_GELU_EXACT_SRC = """
    ulong idx = ulong(thread_position_in_grid.x);
    uint total = uint(meta[0]);
    if (idx >= ulong(total)) return;
    float v = float(x[idx]);
    float z = fabs(v) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erfc_z = poly * fast::exp(-z * z);
    float cdf = (v >= 0.0f) ? (1.0f - 0.5f * erfc_z) : (0.5f * erfc_z);
    out[idx] = T_OUT(v * cdf);
"""

_GELU_EXACT_VEC4_SRC = """
    ulong base = ulong(thread_position_in_grid.x) * 4ul;
    uint total = uint(meta[0]);
    if (base >= ulong(total)) return;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        float v = float(x[base + k]);
        float z = fabs(v) * 0.7071067811865475f;
        float t = 1.0f / (1.0f + 0.3275911f * z);
        float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        float erfc_z = poly * fast::exp(-z * z);
        float cdf = (v >= 0.0f) ? (1.0f - 0.5f * erfc_z) : (0.5f * erfc_z);
        out[base + k] = T_OUT(v * cdf);
    }
"""

_LBS_DEFORM_SRC = """
    uint v = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint V = uint(meta[0]);
    uint T = uint(meta[1]);
    uint M = uint(meta[2]);
    uint K = uint(meta[3]);
    if (v >= V || t >= T) return;

    float vx = rest_verts[v * 3u + 0u];
    float vy = rest_verts[v * 3u + 1u];
    float vz = rest_verts[v * 3u + 2u];

    float wsum = 0.0f;
    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;

    uint wbase = v * K;
    ulong frame_j_off = ulong(t) * ulong(M);
    for (uint k = 0u; k < K; ++k) {
        float w = weights[wbase + k];
        wsum += w;
        uint j = uint(indices[wbase + k]);
        float dx = vx - rest_joints[j * 3u + 0u];
        float dy = vy - rest_joints[j * 3u + 1u];
        float dz = vz - rest_joints[j * 3u + 2u];

        ulong rbase = (frame_j_off + ulong(j)) * 9ul;
        ulong pbase = (frame_j_off + ulong(j)) * 3ul;
        float mx = rots[rbase + 0ul] * dx + rots[rbase + 1ul] * dy + rots[rbase + 2ul] * dz + pos[pbase + 0ul];
        float my = rots[rbase + 3ul] * dx + rots[rbase + 4ul] * dy + rots[rbase + 5ul] * dz + pos[pbase + 1ul];
        float mz = rots[rbase + 6ul] * dx + rots[rbase + 7ul] * dy + rots[rbase + 8ul] * dz + pos[pbase + 2ul];
        px += w * mx;
        py += w * my;
        pz += w * mz;
    }
    float res = max(1.0f - wsum, 0.0f);
    ulong obase = (ulong(t) * ulong(V) + ulong(v)) * 3ul;
    out[obase + 0ul] = px + res * vx;
    out[obase + 1ul] = py + res * vy;
    out[obase + 2ul] = pz + res * vz;
"""

_RASTER_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_RASTER_DEPTH_SRC = """
    uint f = thread_position_in_grid.x;
    uint F = uint(meta[0]);
    uint W = uint(meta[1]);
    uint H = uint(meta[2]);
    if (f >= F) return;

    uint i0 = uint(faces[f * 3u + 0u]);
    uint i1 = uint(faces[f * 3u + 1u]);
    uint i2 = uint(faces[f * 3u + 2u]);

    float x0 = screen[i0 * 3u + 0u], y0 = screen[i0 * 3u + 1u], z0 = screen[i0 * 3u + 2u];
    float x1 = screen[i1 * 3u + 0u], y1 = screen[i1 * 3u + 1u], z1 = screen[i1 * 3u + 2u];
    float x2 = screen[i2 * 3u + 0u], y2 = screen[i2 * 3u + 1u], z2 = screen[i2 * 3u + 2u];

    if (z0 <= 0.0f || z1 <= 0.0f || z2 <= 0.0f) return;

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabs(area) < 1e-5f) return;
    float inv_area = 1.0f / area;

    int min_x = max(0, int(floor(min(x0, min(x1, x2)))));
    int max_x = min(int(W) - 1, int(ceil(max(x0, max(x1, x2)))));
    int min_y = max(0, int(floor(min(y0, min(y1, y2)))));
    int max_y = min(int(H) - 1, int(ceil(max(y0, max(y1, y2)))));
    if (min_x > max_x || min_y > max_y) return;

    device atomic_uint* z_atom = (device atomic_uint*)depth_buf;
    for (int py = min_y; py <= max_y; ++py) {
        float cy = float(py) + 0.5f;
        for (int px = min_x; px <= max_x; ++px) {
            float cx = float(px) + 0.5f;
            float w0 = ((x1 - cx) * (y2 - cy) - (y1 - cy) * (x2 - cx)) * inv_area;
            float w1 = ((x2 - cx) * (y0 - cy) - (y2 - cy) * (x0 - cx)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                float z = w0 * z0 + w1 * z1 + w2 * z2;
                if (z > 0.0f) {
                    uint z_bits = as_type<uint>(z);
                    atomic_fetch_min_explicit(&z_atom[uint(py) * W + uint(px)], z_bits, memory_order_relaxed);
                }
            }
        }
    }
"""

_RASTER_SHADE_SRC = """
    uint f = thread_position_in_grid.x;
    uint F = uint(meta[0]);
    uint W = uint(meta[1]);
    uint H = uint(meta[2]);
    if (f >= F) return;

    uint i0 = uint(faces[f * 3u + 0u]);
    uint i1 = uint(faces[f * 3u + 1u]);
    uint i2 = uint(faces[f * 3u + 2u]);

    float x0 = screen[i0 * 3u + 0u], y0 = screen[i0 * 3u + 1u], z0 = screen[i0 * 3u + 2u];
    float x1 = screen[i1 * 3u + 0u], y1 = screen[i1 * 3u + 1u], z1 = screen[i1 * 3u + 2u];
    float x2 = screen[i2 * 3u + 0u], y2 = screen[i2 * 3u + 1u], z2 = screen[i2 * 3u + 2u];

    if (z0 <= 0.0f || z1 <= 0.0f || z2 <= 0.0f) return;

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabs(area) < 1e-5f) return;
    float inv_area = 1.0f / area;

    int min_x = max(0, int(floor(min(x0, min(x1, x2)))));
    int max_x = min(int(W) - 1, int(ceil(max(x0, max(x1, x2)))));
    int min_y = max(0, int(floor(min(y0, min(y1, y2)))));
    int max_y = min(int(H) - 1, int(ceil(max(y0, max(y1, y2)))));
    if (min_x > max_x || min_y > max_y) return;

    float3 n0 = float3(normals[i0 * 3u + 0u], normals[i0 * 3u + 1u], normals[i0 * 3u + 2u]);
    float3 n1 = float3(normals[i1 * 3u + 0u], normals[i1 * 3u + 1u], normals[i1 * 3u + 2u]);
    float3 n2 = float3(normals[i2 * 3u + 0u], normals[i2 * 3u + 1u], normals[i2 * 3u + 2u]);

    float3 c0 = float3(colors[i0 * 3u + 0u], colors[i0 * 3u + 1u], colors[i0 * 3u + 2u]);
    float3 c1 = float3(colors[i1 * 3u + 0u], colors[i1 * 3u + 1u], colors[i1 * 3u + 2u]);
    float3 c2 = float3(colors[i2 * 3u + 0u], colors[i2 * 3u + 1u], colors[i2 * 3u + 2u]);

    float3 lkey = normalize(float3(light[0], light[1], light[2]));
    float3 lfill = normalize(float3(light[3], light[4], light[5]));
    float3 vdir = normalize(float3(light[6], light[7], light[8]));

    for (int py = min_y; py <= max_y; ++py) {
        float cy = float(py) + 0.5f;
        for (int px = min_x; px <= max_x; ++px) {
            float cx = float(px) + 0.5f;
            float w0 = ((x1 - cx) * (y2 - cy) - (y1 - cy) * (x2 - cx)) * inv_area;
            float w1 = ((x2 - cx) * (y0 - cy) - (y2 - cy) * (x0 - cx)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                float z = w0 * z0 + w1 * z1 + w2 * z2;
                uint pidx = uint(py) * W + uint(px);
                uint z_bits = as_type<uint>(z);
                if (z_bits <= depth_buf[pidx] + 2u) {
                    float3 n = normalize(w0 * n0 + w1 * n1 + w2 * n2 + float3(1e-7f));
                    if (dot(n, vdir) < 0.0f) n = -n;
                    float diff1 = max(dot(n, lkey), 0.0f);
                    float diff2 = max(dot(n, lfill), 0.0f);
                    float3 hvec = normalize(lkey + vdir);
                    float spec = pow(max(dot(n, hvec), 0.0f), 28.0f);
                    float rim = pow(1.0f - max(dot(n, vdir), 0.0f), 3.0f);
                    float3 base_col = w0 * c0 + w1 * c1 + w2 * c2;
                    float3 rgb = base_col * (0.34f + 0.62f * diff1 + 0.20f * diff2)
                        + float3(0.18f, 0.20f, 0.22f) * spec
                        + float3(0.10f, 0.16f, 0.18f) * rim;
                    rgb = clamp(rgb, 0.0f, 1.0f);
                    img[pidx * 4u + 0u] = rgb.x;
                    img[pidx * 4u + 1u] = rgb.y;
                    img[pidx * 4u + 2u] = rgb.z;
                    img[pidx * 4u + 3u] = 1.0f;
                }
            }
        }
    }
"""

_LN_F32_KERNEL = None
_RES_LN_F32_KERNEL = None
_RES_LN_HALF_BIAS_F32_KERNEL = None
_CONCAT_CAST_KERNEL = None
_QKV_RMSNORM_ROPE_KERNEL = None
_QKV_RMSNORM_KERNEL = None
_HEAD_RMSNORM_KERNEL = None
_GELU_EXACT_KERNEL = None
_GELU_EXACT_VEC4_KERNEL = None
_LBS_DEFORM_KERNEL = None
_RASTER_DEPTH_KERNEL = None
_RASTER_SHADE_KERNEL = None


def _get_ln_f32_kernel():
    global _LN_F32_KERNEL
    if _LN_F32_KERNEL is None:
        _LN_F32_KERNEL = mx.fast.metal_kernel(
            name="amv2_layernorm_f32",
            input_names=["x", "w", "b", "eps", "meta"],
            output_names=["out"],
            source=_LN_F32_SRC,
        )
    return _LN_F32_KERNEL


def _get_res_ln_f32_kernel():
    global _RES_LN_F32_KERNEL
    if _RES_LN_F32_KERNEL is None:
        _RES_LN_F32_KERNEL = mx.fast.metal_kernel(
            name="amv2_res_layernorm_f32",
            input_names=["x", "y", "w", "b", "eps", "meta"],
            output_names=["x_out", "ln_out"],
            source=_RES_LN_F32_SRC,
        )
    return _RES_LN_F32_KERNEL


def _get_res_ln_half_bias_f32_kernel():
    global _RES_LN_HALF_BIAS_F32_KERNEL
    if _RES_LN_HALF_BIAS_F32_KERNEL is None:
        _RES_LN_HALF_BIAS_F32_KERNEL = mx.fast.metal_kernel(
            name="amv2_res_layernorm_half_bias_f32",
            input_names=["x", "y_cond", "bias_uncond", "w", "b", "eps", "meta"],
            output_names=["x_out", "ln_out"],
            source=_RES_LN_HALF_BIAS_F32_SRC,
        )
    return _RES_LN_HALF_BIAS_F32_KERNEL


def _get_concat_cast_kernel():
    global _CONCAT_CAST_KERNEL
    if _CONCAT_CAST_KERNEL is None:
        _CONCAT_CAST_KERNEL = mx.fast.metal_kernel(
            name="amv2_concat_cast",
            input_names=["a", "b", "meta"],
            output_names=["out"],
            source=_CONCAT_CAST_SRC,
        )
    return _CONCAT_CAST_KERNEL


def _get_qkv_rmsnorm_rope_kernel():
    global _QKV_RMSNORM_ROPE_KERNEL
    if _QKV_RMSNORM_ROPE_KERNEL is None:
        _QKV_RMSNORM_ROPE_KERNEL = mx.fast.metal_kernel(
            name="amv2_qkv_rmsnorm_rope_transpose",
            input_names=["qkv", "wq", "wk", "cos_tab", "sin_tab", "eps", "meta"],
            output_names=["q_out", "k_out", "v_out"],
            source=_QKV_RMSNORM_ROPE_TRANSPOSE_SRC,
        )
    return _QKV_RMSNORM_ROPE_KERNEL


def _get_qkv_rmsnorm_kernel():
    global _QKV_RMSNORM_KERNEL
    if _QKV_RMSNORM_KERNEL is None:
        _QKV_RMSNORM_KERNEL = mx.fast.metal_kernel(
            name="amv2_qkv_rmsnorm_transpose",
            input_names=["qkv", "wq", "wk", "eps", "meta"],
            output_names=["q_out", "k_out", "v_out"],
            source=_QKV_RMSNORM_TRANSPOSE_SRC,
        )
    return _QKV_RMSNORM_KERNEL


def _get_head_rmsnorm_kernel():
    global _HEAD_RMSNORM_KERNEL
    if _HEAD_RMSNORM_KERNEL is None:
        _HEAD_RMSNORM_KERNEL = mx.fast.metal_kernel(
            name="amv2_head_rmsnorm_transpose",
            input_names=["x", "w", "eps", "meta"],
            output_names=["out"],
            source=_HEAD_RMSNORM_TRANSPOSE_SRC,
        )
    return _HEAD_RMSNORM_KERNEL


def _get_gelu_exact_kernel():
    global _GELU_EXACT_KERNEL
    if _GELU_EXACT_KERNEL is None:
        _GELU_EXACT_KERNEL = mx.fast.metal_kernel(
            name="amv2_gelu_exact",
            input_names=["x", "meta"],
            output_names=["out"],
            source=_GELU_EXACT_SRC,
        )
    return _GELU_EXACT_KERNEL


def _get_gelu_exact_vec4_kernel():
    global _GELU_EXACT_VEC4_KERNEL
    if _GELU_EXACT_VEC4_KERNEL is None:
        _GELU_EXACT_VEC4_KERNEL = mx.fast.metal_kernel(
            name="amv2_gelu_exact_vec4",
            input_names=["x", "meta"],
            output_names=["out"],
            source=_GELU_EXACT_VEC4_SRC,
        )
    return _GELU_EXACT_VEC4_KERNEL


def _get_lbs_deform_kernel():
    global _LBS_DEFORM_KERNEL
    if _LBS_DEFORM_KERNEL is None:
        _LBS_DEFORM_KERNEL = mx.fast.metal_kernel(
            name="amv2_lbs_deform",
            input_names=["rest_verts", "indices", "weights", "rest_joints", "rots", "pos", "meta"],
            output_names=["out"],
            source=_LBS_DEFORM_SRC,
        )
    return _LBS_DEFORM_KERNEL


def _get_raster_depth_kernel():
    global _RASTER_DEPTH_KERNEL
    if _RASTER_DEPTH_KERNEL is None:
        _RASTER_DEPTH_KERNEL = mx.fast.metal_kernel(
            name="amv2_raster_depth",
            input_names=["screen", "faces", "meta"],
            output_names=["depth_buf"],
            source=_RASTER_DEPTH_SRC,
            header=_RASTER_HEADER,
            atomic_outputs=True,
        )
    return _RASTER_DEPTH_KERNEL


def _get_raster_shade_kernel():
    global _RASTER_SHADE_KERNEL
    if _RASTER_SHADE_KERNEL is None:
        _RASTER_SHADE_KERNEL = mx.fast.metal_kernel(
            name="amv2_raster_shade",
            input_names=["screen", "faces", "normals", "colors", "depth_buf", "light", "meta"],
            output_names=["img"],
            source=_RASTER_SHADE_SRC,
            header=_RASTER_HEADER,
        )
    return _RASTER_SHADE_KERNEL


def metal_layernorm_f32(x, weight, bias, eps=1e-5, out_dtype=None):
    orig_shape = x.shape
    d = orig_shape[-1]
    rows = x.size // d
    target_dtype = x.dtype if out_dtype is None else out_dtype
    x_c = mx.contiguous(x)
    return _get_ln_f32_kernel()(
        inputs=[x_c, weight, bias, _f32_scalar(eps), _u32_meta(d)],
        template=[("T_IN", x_c.dtype), ("T_OUT", target_dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[target_dtype],
    )[0]


def metal_res_layernorm_f32(x, y, weight, bias, eps=1e-5, out_dtype=None):
    orig_shape = x.shape
    d = orig_shape[-1]
    rows = x.size // d
    target_dtype = x.dtype if out_dtype is None else out_dtype
    x_c = mx.contiguous(x)
    y_c = mx.contiguous(y)
    return _get_res_ln_f32_kernel()(
        inputs=[x_c, y_c, weight, bias, _f32_scalar(eps), _u32_meta(d)],
        template=[("T_X", x_c.dtype), ("T_Y", y_c.dtype), ("T_OUT", target_dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape, orig_shape],
        output_dtypes=[mx.float32, target_dtype],
    )


def metal_res_layernorm_half_bias_f32(x, y_cond, bias_uncond, weight, bias, eps=1e-5, out_dtype=None):
    orig_shape = x.shape
    d = orig_shape[-1]
    rows = x.size // d
    half_rows = rows // 2
    target_dtype = x.dtype if out_dtype is None else out_dtype
    x_c = mx.contiguous(x)
    y_c = mx.contiguous(y_cond)
    b_u = mx.contiguous(bias_uncond.astype(y_c.dtype))
    return _get_res_ln_half_bias_f32_kernel()(
        inputs=[x_c, y_c, b_u, weight, bias, _f32_scalar(eps), _u32_meta(d, half_rows)],
        template=[("T_X", x_c.dtype), ("T_Y", y_c.dtype), ("T_OUT", target_dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape, orig_shape],
        output_dtypes=[mx.float32, target_dtype],
    )


def metal_concat_cast(a, b, out_dtype):
    orig_shape = a.shape
    d = orig_shape[-1]
    rows = a.size // d
    a_c = mx.contiguous(a)
    b_c = mx.contiguous(b)
    out_shape = (*orig_shape[:-1], 2 * d)
    return _get_concat_cast_kernel()(
        inputs=[a_c, b_c, _u32_meta(d)],
        template=[("T_IN", a_c.dtype), ("T_OUT", out_dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
    )[0]


def metal_qkv_rmsnorm_rope_transpose(qkv, wq, wk, cos_tab, sin_tab, num_heads, eps=1e-6, out_dtype=None):
    b, n, three_c = qkv.shape
    d = (three_c // 3) // num_heads
    target_dtype = qkv.dtype if out_dtype is None else out_dtype
    qkv_c = mx.contiguous(qkv)
    cos_c = mx.contiguous(cos_tab.astype(mx.float32))
    sin_c = mx.contiguous(sin_tab.astype(mx.float32))
    out_shape = (b, num_heads, n, d)
    return _get_qkv_rmsnorm_rope_kernel()(
        inputs=[qkv_c, wq, wk, cos_c, sin_c, _f32_scalar(eps), _u32_meta(n, num_heads, d)],
        template=[("T_IN", qkv_c.dtype), ("T_OUT", target_dtype)],
        grid=(n * 32, num_heads, b),
        threadgroup=(32, 1, 1),
        output_shapes=[out_shape, out_shape, out_shape],
        output_dtypes=[target_dtype, target_dtype, target_dtype],
    )


def metal_qkv_rmsnorm_transpose(qkv, wq, wk, num_heads, eps=1.1920929e-7, out_dtype=None):
    b, n, three_c = qkv.shape
    d = (three_c // 3) // num_heads
    target_dtype = qkv.dtype if out_dtype is None else out_dtype
    qkv_c = mx.contiguous(qkv)
    out_shape = (b, num_heads, n, d)
    return _get_qkv_rmsnorm_kernel()(
        inputs=[qkv_c, wq, wk, _f32_scalar(eps), _u32_meta(n, num_heads, d)],
        template=[("T_IN", qkv_c.dtype), ("T_OUT", target_dtype)],
        grid=(n * 32, num_heads, b),
        threadgroup=(32, 1, 1),
        output_shapes=[out_shape, out_shape, out_shape],
        output_dtypes=[target_dtype, target_dtype, target_dtype],
    )


def metal_head_rmsnorm_transpose(x, w, num_heads, eps=1e-6, out_dtype=None):
    b, n, c = x.shape
    d = c // num_heads
    target_dtype = x.dtype if out_dtype is None else out_dtype
    x_c = mx.contiguous(x)
    return _get_head_rmsnorm_kernel()(
        inputs=[x_c, w, _f32_scalar(eps), _u32_meta(n, num_heads, d)],
        template=[("T_IN", x_c.dtype), ("T_OUT", target_dtype)],
        grid=(n * 32, num_heads, b),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, num_heads, n, d)],
        output_dtypes=[target_dtype],
    )[0]


def metal_gelu_exact(x, out_dtype=None):
    target_dtype = x.dtype if out_dtype is None else out_dtype
    x_c = mx.contiguous(x)
    total = x_c.size
    if total % 4 == 0:
        return _get_gelu_exact_vec4_kernel()(
            inputs=[x_c, _u32_meta(total)],
            template=[("T_IN", x_c.dtype), ("T_OUT", target_dtype)],
            grid=(total // 4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[target_dtype],
        )[0]
    return _get_gelu_exact_kernel()(
        inputs=[x_c, _u32_meta(total)],
        template=[("T_IN", x_c.dtype), ("T_OUT", target_dtype)],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[target_dtype],
    )[0]


def metal_lbs_deform(rest_verts, indices, weights, rest_joints, rotations, positions):
    v = rest_verts.shape[0]
    k = indices.shape[1]
    t, m = positions.shape[0], positions.shape[1]
    rv = mx.contiguous(rest_verts.astype(mx.float32))
    idx = mx.contiguous(indices.astype(mx.uint32))
    w = mx.contiguous(weights.astype(mx.float32))
    rj = mx.contiguous(rest_joints.astype(mx.float32))
    rot = mx.contiguous(rotations.astype(mx.float32))
    pos = mx.contiguous(positions.astype(mx.float32))
    return _get_lbs_deform_kernel()(
        inputs=[rv, idx, w, rj, rot, pos, _u32_meta(v, t, m, k)],
        grid=(v, t, 1),
        threadgroup=(min(v, 256), 1, 1),
        output_shapes=[(t, v, 3)],
        output_dtypes=[mx.float32],
    )[0]


def metal_rasterize_mesh(screen_xyz, faces, vertex_normals, vertex_colors, width, height, light_params):
    num_faces = faces.shape[0]
    s_c = mx.contiguous(screen_xyz.astype(mx.float32))
    f_c = mx.contiguous(faces.astype(mx.uint32))
    n_c = mx.contiguous(vertex_normals.astype(mx.float32))
    c_c = mx.contiguous(vertex_colors.astype(mx.float32))
    l_c = mx.contiguous(light_params.astype(mx.float32))
    meta = _u32_meta(num_faces, width, height)
    depth_buf = _get_raster_depth_kernel()(
        inputs=[s_c, f_c, meta],
        grid=(num_faces, 1, 1),
        threadgroup=(min(num_faces, 256), 1, 1),
        output_shapes=[(height * width,)],
        output_dtypes=[mx.uint32],
        init_value=0x7F800000,
    )[0]
    img = _get_raster_shade_kernel()(
        inputs=[s_c, f_c, n_c, c_c, depth_buf, l_c, meta],
        grid=(num_faces, 1, 1),
        threadgroup=(min(num_faces, 256), 1, 1),
        output_shapes=[(height, width, 4)],
        output_dtypes=[mx.float32],
        init_value=0.0,
    )[0]
    return img
