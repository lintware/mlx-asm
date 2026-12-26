from dataclasses import dataclass, field
from functools import cached_property

import mlx.core as mx

HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""


@dataclass(frozen=True)
class Kernel:
    name: str
    inputs: tuple
    outputs: tuple
    source: str
    header: str = field(default=HEADER, repr=False)

    @cached_property
    def compiled(self):
        return mx.fast.metal_kernel(
            name=self.name,
            input_names=list(self.inputs),
            output_names=list(self.outputs),
            header=self.header,
            source=self.source,
        )

    def __call__(self, inputs, grid, threadgroup, shapes, dtypes, template=()):
        return self.compiled(
            inputs=inputs,
            template=list(template),
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=shapes,
            output_dtypes=dtypes,
        )


_ROW_START = """
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd = simdgroup_index_in_threadgroup;
        constexpr uint SPANS = uint(D) / 1024u;
        ulong base = ulong(row) * ulong(D / 8);
"""

_ROW_LOAD = """
        threadgroup float sum_tg[4];
        threadgroup float square_tg[4];
        float vals[SPANS * 8u];
        float s1 = 0.0f, s2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < SPANS; ++i) {
            uint c8 = tid + i * 128u;
            bfloat16_t xb[8];
            *((thread uint4*)xb) = ((device const uint4*)x)[base + c8];
            LOAD_EXTRA
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 8u; ++k) {
                float v = LOAD_VALUE;
                vals[i * 8u + k] = v;
                s1 += v;
                s2 += v * v;
            }
            LOAD_STORE
        }
        s1 = simd_sum(s1);
        s2 = simd_sum(s2);
        if (lane == 0u) {
            sum_tg[simd] = s1;
            square_tg[simd] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = (sum_tg[0] + sum_tg[1]) + (sum_tg[2] + sum_tg[3]);
        float squares = (square_tg[0] + square_tg[1]) + (square_tg[2] + square_tg[3]);
"""

_LAYER_STATS = """
        float mean = total / float(D);
        float inverse = rsqrt(max(squares / float(D) - mean * mean, 0.0f) + 1e-6f);
"""

_RMS_STATS = """
        float inverse = rsqrt(squares / float(D) + 1e-6f);
"""


def _row_load(value, extra="", store=""):
    return (
        _ROW_START
        + _ROW_LOAD.replace("LOAD_VALUE", value).replace("LOAD_EXTRA", extra).replace("LOAD_STORE", store)
    )


_EMIT_ADALN = """
        ulong at = ulong(row / cfg[0]) * ulong(D);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < SPANS; ++i) {
            uint c8 = tid + i * 128u;
            bfloat16_t ob[8];
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 8u; ++k) {
                ulong c = at + ulong(c8 * 8u + k);
                float n = (vals[i * 8u + k] - mean) * inverse;
                ob[k] = bfloat16_t(n * (1.0f + float(scale[c])) + float(shift[c]));
            }
            ((device uint4*)out)[base + c8] = *((thread uint4*)ob);
        }
"""

_EMIT_AFFINE = """
        #pragma clang loop unroll(full)
        for (uint i = 0; i < SPANS; ++i) {
            uint c8 = tid + i * 128u;
            bfloat16_t ob[8];
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 8u; ++k) {
                uint c = c8 * 8u + k;
                ob[k] = bfloat16_t((vals[i * 8u + k] - mean) * inverse * float(weight[c]) + float(bias[c]));
            }
            ((device uint4*)out)[base + c8] = *((thread uint4*)ob);
        }
"""

_LOAD_OTHER = """
            bfloat16_t yb[8], sb[8];
            *((thread uint4*)yb) = ((device const uint4*)y)[base + c8];
"""
_STORE_SUM = "((device uint4*)sum)[base + c8] = *((thread uint4*)sb);"

ADALN = Kernel(
    "pixr_adaln", ("x", "scale", "shift", "cfg"), ("out",), _row_load("float(xb[k])") + _LAYER_STATS + _EMIT_ADALN
)

ADD_ADALN = Kernel(
    "pixr_add_adaln",
    ("x", "y", "scale", "shift", "cfg"),
    ("sum", "out"),
    _row_load("float(sb[k] = bfloat16_t(float(xb[k]) + float(yb[k])))", _LOAD_OTHER, _STORE_SUM)
    + _LAYER_STATS
    + _EMIT_ADALN,
)

GATED_ADD_NORM = Kernel(
    "pixr_gated_add_norm",
    ("x", "y", "gate", "weight", "bias", "cfg"),
    ("sum", "out"),
    _row_load(
        "float(sb[k] = bfloat16_t(float(xb[k]) + float(yb[k]) * float(gate[gate_at + ulong(c8 * 8u + k)])))",
        _LOAD_OTHER + "ulong gate_at = ulong(row / cfg[0]) * ulong(D);",
        _STORE_SUM,
    )
    + _LAYER_STATS
    + _EMIT_AFFINE,
)

_EMIT_HEADS = """
        uint rows = threadgroups_per_grid.x;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < SPANS; ++i) {
            uint c8 = tid + i * 128u;
            uint head = c8 >> 4, d8 = c8 & 15u;
            float rb[8];
            bfloat16_t ob[8];
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 8u; ++k) rb[k] = vals[i * 8u + k] * inverse * float(weight[c8 * 8u + k]);
            EMIT
            ulong to = (ulong(head) * ulong(rows) + ulong(row)) * 16ul + ulong(d8);
            ((device uint4*)out)[to] = *((thread uint4*)ob);
        }
"""

_EMIT_PLAIN = """
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 8u; ++k) ob[k] = bfloat16_t(rb[k]);
"""

_EMIT_ROTATED = """
            ulong turn = ulong(row) * 64ul + ulong(d8 * 4u);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4u; ++k) {
                float c = cos_table[turn + k], s = sin_table[turn + k];
                ob[2u * k] = bfloat16_t(rb[2u * k] * c - rb[2u * k + 1u] * s);
                ob[2u * k + 1u] = bfloat16_t(rb[2u * k] * s + rb[2u * k + 1u] * c);
            }
"""

RMS_HEADS = Kernel(
    "pixr_rms_heads",
    ("x", "weight"),
    ("out",),
    _row_load("float(xb[k])") + _RMS_STATS + _EMIT_HEADS.replace("EMIT", _EMIT_PLAIN),
)

RMS_ROPE_HEADS = Kernel(
    "pixr_rms_rope_heads",
    ("x", "weight", "cos_table", "sin_table"),
    ("out",),
    _row_load("float(xb[k])") + _RMS_STATS + _EMIT_HEADS.replace("EMIT", _EMIT_ROTATED),
)

DEQUANTIZE_TRANSPOSED = Kernel(
    "pixr_dequantize_transposed",
    ("Wq", "Sc", "Bi", "cfg"),
    ("Wt",),
    """
        uint n0 = threadgroup_position_in_grid.x * 32u;
        uint k0 = threadgroup_position_in_grid.y * 64u;
        uint tid = thread_position_in_threadgroup.x;
        uint N = cfg[0], K = cfg[1];
        uint r = tid >> 2, c4 = (tid & 3u) * 16u;
        uint from = n0 + r;
        uint4 qw = *((device const uint4*)(Wq + ulong(from) * ulong(K >> 2) + ((k0 + c4) >> 2)));
        ulong group = ulong(from) * ulong(K >> 6) + (k0 >> 6);
        float sc = float(Sc[group]), bi = float(Bi[group]);
        threadgroup bfloat tile[64 * 32];
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4u; ++w) {
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 4u; ++b) {
                tile[(c4 + w * 4u + b) * 32u + r] = bfloat(float((qw[w] >> (8u * b)) & 255u) * sc + bi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cn = (tid & 3u) * 8u;
        #pragma clang loop unroll(full)
        for (uint half_at = 0; half_at < 64u; half_at += 32u) {
            uint k = r + half_at;
            *((device uint4*)(Wt + ulong(k0 + k) * ulong(N) + n0 + cn)) = *((threadgroup uint4*)(tile + k * 32u + cn));
        }
""",
)

_GEMM = """
        uint M = cfg[0], N = cfg[1], K = cfg[2];
        uint n0 = threadgroup_position_in_grid.x << 6;
        uint m0 = threadgroup_position_in_grid.y << 6;
        uint tid = thread_position_in_threadgroup.x;
        uint simd = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint sgr = simd >> 1, sgc = simd & 1u;

        threadgroup bfloat sa[64 * 32];
        threadgroup bfloat sb[64 * 32];

        simdgroup_matrix<float, 8, 8> mc[16];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint ra = tid >> 2, ca = (tid & 3u) * 8u;
        uint ia = ra >> 3, la = ra & 7u;
        bool ok0 = (m0 + ra < M);
        bool ok1 = (m0 + ra + 32u < M);

        for (uint k0 = 0; k0 < K; k0 += 32u) {
            uint4 a0 = ok0 ? *((device const uint4*)(A + ulong(m0 + ra) * ulong(K) + k0 + ca)) : uint4(0);
            uint4 a1 = ok1 ? *((device const uint4*)(A + ulong(m0 + ra + 32u) * ulong(K) + k0 + ca)) : uint4(0);
            uint4 b0 = *((device const uint4*)(B + ulong(k0 + ra) * ulong(N) + n0 + ca));
            uint4 b1 = *((device const uint4*)(B + ulong(k0 + ra) * ulong(N) + n0 + ca + 32u));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *((threadgroup uint4*)(sa + (ca + ia) * 64u + la * 8u)) = a0;
            *((threadgroup uint4*)(sa + (ca + ia + 4u) * 64u + la * 8u)) = a1;
            *((threadgroup uint4*)(sb + (ia * 8u + (ca >> 3)) * 64u + la * 8u)) = b0;
            *((threadgroup uint4*)(sb + (ia * 8u + (ca >> 3) + 4u) * 64u + la * 8u)) = b1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const bfloat* pa = sa + sgr * 256u;
            threadgroup const bfloat* pb = sb + sgc * 256u;
            #pragma clang loop unroll(full)
            for (uint ik = 0; ik < 4u; ++ik) {
                simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) simdgroup_load(mb[j], pb + j * 64u, 8);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; ++i) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                    }
                }
                pa += 512u;
                pb += 512u;
            }
        }
        uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
        uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            uint r = m0 + sgr * 32u + i * 8u + lane_row;
            if (r >= M) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 2u; ++e) {
                    uint c = n0 + sgc * 32u + j * 8u + lane_col + e;
                    float v = mc[i * 4u + j].thread_elements()[e] + float(Bias[c]);
                    ulong at = ulong(r) * ulong(N) + ulong(c);
                    EMIT
                }
            }
        }
"""

LINEAR = Kernel("pixr_linear", ("A", "B", "Bias", "cfg"), ("C",), _GEMM.replace("EMIT", "C[at] = bfloat16_t(v);"))

LINEAR_GELU = Kernel(
    "pixr_linear_gelu",
    ("A", "B", "Bias", "cfg"),
    ("C",),
    _GEMM.replace(
        "EMIT",
        """
                    float t = tanh(0.7978845608028654f * (v + 0.044715f * v * v * v));
                    C[at] = bfloat16_t(v > 10.0f ? v : (v < -10.0f ? 0.0f : 0.5f * v * (1.0f + t)));
""",
    ),
)

LINEAR_GATED_ADD = Kernel(
    "pixr_linear_gated_add",
    ("A", "B", "Bias", "Residual", "Gate", "cfg"),
    ("C",),
    _GEMM.replace(
        "EMIT",
        "C[at] = bfloat16_t(float(Residual[at]) + v * float(Gate[ulong(r / cfg[3]) * ulong(N) + ulong(c)]));",
    ),
)

LINEAR_HEADS = Kernel(
    "pixr_linear_heads",
    ("A", "B", "Bias", "cfg"),
    ("C",),
    _GEMM.replace(
        "EMIT", "C[(ulong(c >> 7) * ulong(M) + ulong(r)) * 128ul + ulong(c & 127u)] = bfloat16_t(v);"
    ),
)

_LOAD_DENSE = """
                    ulong off = (ulong(head) * ulong(KT) + ulong(k_first + k_row)) * 128ul + ulong(col * 8u);
                    *dk = *((device const uint4*)(K + off));
                    *dv = *((device const uint4*)(V + off));
"""

_LOAD_INT8 = """
                    ulong line = ulong(head) * ulong(KT) + ulong(k_first + k_row);
                    ulong off = line * 128ul + ulong(col * 8u);
                    float ks = float(Ks[line]), vs = float(Vs[line]);
                    bfloat kb[8], vb[8];
                    #pragma clang loop unroll(full)
                    for (uint k = 0; k < 8u; ++k) {
                        kb[k] = bfloat(float(K[off + k]) * ks);
                        vb[k] = bfloat(float(V[off + k]) * vs);
                    }
                    *dk = *((thread uint4*)kb);
                    *dv = *((thread uint4*)vb);
"""

_ATTENTION = """
        uint q_first = threadgroup_position_in_grid.x * 64u;
        uint head = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint simd = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint S = cfg[0], KT = cfg[1], RANGES = cfg[2], HEADS = cfg[3];

        threadgroup bfloat K_sm[16 * 136];
        threadgroup bfloat V_sm[16 * 136];
        constexpr float LOG2E_SCALE = 0.12751743518534824f;

        uint col = tid & 15u, line_at = tid >> 4;
        uint lane_row = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
        uint lane_col = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
        threadgroup uint4* dk = (threadgroup uint4*)(K_sm + line_at * 136u) + col;
        threadgroup uint4* dv = (threadgroup uint4*)(V_sm + line_at * 136u) + col;

        simdgroup_matrix<bfloat, 8, 8> q_mat[16];
        simdgroup_matrix<float, 8, 8> o_mat[16];
        uint q_row = q_first + simd * 8u + lane_row;
        bool q_ok = q_row < S;
        ulong q_at = (ulong(head) * ulong(S) + ulong(q_row)) * 128ul + ulong(lane_col);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 16u; ++t) {
            o_mat[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2u; ++e) {
                q_mat[t].thread_elements()[e] = q_ok ? bfloat(float(Q[q_at + t * 8u + e]) * LOG2E_SCALE) : bfloat(0.0f);
            }
        }

        float peak = -1e30f;
        float mass = 0.0f;

        for (uint range = 0; range < RANGES; ++range) {
            uint k_first = ranges[2u * range], k_count = ranges[2u * range + 1u];
            for (uint k_base = 0; k_base < k_count; k_base += 16u) {
                uint k_row = k_base + line_at;
                if (k_row < k_count) {
                    LOAD
                } else {
                    *dk = uint4(0);
                    *dv = uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> score[2];
                score[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                score[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint group = 0; group < 4u; ++group) {
                    simdgroup_matrix<bfloat, 8, 8> k0[4], k1[4];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4u; ++j) {
                        simdgroup_load(k0[j], K_sm + (group * 4u + j) * 8u, 136, ulong2(0, 0), true);
                        simdgroup_load(k1[j], K_sm + 1088u + (group * 4u + j) * 8u, 136, ulong2(0, 0), true);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(score[0], q_mat[group * 4u + j], k0[j], score[0]);
                        simdgroup_multiply_accumulate(score[1], q_mat[group * 4u + j], k1[j], score[1]);
                    }
                }

                float logit[4];
                bool valid[4];
                float top = -1e30f;
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 4u; ++e) {
                    valid[e] = k_base + (e >> 1) * 8u + lane_col + (e & 1u) < k_count;
                    logit[e] = valid[e] ? score[e >> 1].thread_elements()[e & 1u] : -1e30f;
                    top = max(top, logit[e]);
                }
                top = max(top, simd_shuffle_xor(top, 1));
                top = max(top, simd_shuffle_xor(top, 8));
                float next = max(peak, top);
                float decay = fast::exp2(peak - next);

                simdgroup_matrix<bfloat, 8, 8> prob[2];
                float added = 0.0f;
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 4u; ++e) {
                    float p = valid[e] ? fast::exp2(logit[e] - next) : 0.0f;
                    prob[e >> 1].thread_elements()[e & 1u] = bfloat(p);
                    added += p;
                }
                added += simd_shuffle_xor(added, 1);
                added += simd_shuffle_xor(added, 8);
                mass = mass * decay + added;
                peak = next;

                #pragma clang loop unroll(full)
                for (uint t = 0; t < 16u; ++t) {
                    o_mat[t].thread_elements()[0] *= decay;
                    o_mat[t].thread_elements()[1] *= decay;
                }
                #pragma clang loop unroll(full)
                for (uint side = 0; side < 2u; ++side) {
                    #pragma clang loop unroll(full)
                    for (uint group = 0; group < 2u; ++group) {
                        simdgroup_matrix<bfloat, 8, 8> v_mat[8];
                        simdgroup_barrier(mem_flags::mem_none);
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8u; ++j) {
                            simdgroup_load(v_mat[j], V_sm + side * 1088u + (group * 8u + j) * 8u, 136);
                        }
                        simdgroup_barrier(mem_flags::mem_none);
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8u; ++j) {
                            uint t = group * 8u + j;
                            simdgroup_multiply_accumulate(o_mat[t], prob[side], v_mat[j], o_mat[t]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (q_ok) {
            float inverse = 1.0f / mass;
            ulong to = (ulong(q_row) * ulong(HEADS) + ulong(head)) * 128ul + ulong(lane_col);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 16u; ++t) {
                Out[to + t * 8u] = bfloat16_t(o_mat[t].thread_elements()[0] * inverse);
                Out[to + t * 8u + 1u] = bfloat16_t(o_mat[t].thread_elements()[1] * inverse);
            }
        }
"""

ATTENTION = Kernel(
    "pixr_attention", ("Q", "K", "V", "ranges", "cfg"), ("Out",), _ATTENTION.replace("LOAD\n", _LOAD_DENSE + "\n")
)

ATTENTION_INT8 = Kernel(
    "pixr_attention_int8",
    ("Q", "K", "V", "Ks", "Vs", "ranges", "cfg"),
    ("Out",),
    _ATTENTION.replace("LOAD\n", _LOAD_INT8 + "\n"),
)

_GRID_START = """
        uint3 at = thread_position_in_grid;
        uint H = cfg[0], W = cfg[1], C = cfg[2], P = cfg[3];
"""

EDGE_PAD = Kernel(
    "pixr_edge_pad",
    ("x", "cfg"),
    ("out",),
    _GRID_START
    + """
        uint wide = W + 2u * P, tall = H + 2u * P;
        uint n = at.z / tall, r = at.z % tall;
        uint row = uint(clamp(int(r) - int(P), 0, int(H) - 1));
        uint column = uint(clamp(int(at.y) - int(P), 0, int(W) - 1));
        ulong from = ((ulong(n) * H + row) * W + column) * C + at.x * 4u;
        ulong to = (ulong(at.z) * wide + at.y) * C + at.x * 4u;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            float v = float(x[from + k]);
            out[to + k] = T(SILU ? v / (1.0f + exp(-v)) : v);
        }
""",
)

UPSAMPLE_EDGE_PAD = Kernel(
    "pixr_upsample_edge_pad",
    ("x", "cfg"),
    ("out",),
    _GRID_START
    + """
        uint wide = 2u * W + 2u, tall = 2u * H + 2u;
        uint n = at.z / tall, r = at.z % tall;
        int y = clamp(int(r) - 1, 0, int(2u * H) - 1), c = clamp(int(at.y) - 1, 0, int(2u * W) - 1);
        int y0 = y >> 1, c0 = c >> 1;
        int y1 = clamp(y0 + ((y & 1) != 0 ? 1 : -1), 0, int(H) - 1);
        int c1 = clamp(c0 + ((c & 1) != 0 ? 1 : -1), 0, int(W) - 1);
        ulong near = (ulong(n) * H + ulong(y0)) * W, far = (ulong(n) * H + ulong(y1)) * W;
        ulong to = (ulong(at.z) * wide + at.y) * C + at.x * 4u;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            uint d = at.x * 4u + k;
            float upper = 0.75f * float(x[(near + ulong(c0)) * C + d]) + 0.25f * float(x[(near + ulong(c1)) * C + d]);
            float lower = 0.75f * float(x[(far + ulong(c0)) * C + d]) + 0.25f * float(x[(far + ulong(c1)) * C + d]);
            out[to + k] = T(0.75f * upper + 0.25f * lower);
        }
""",
)

WARP = Kernel(
    "pixr_warp",
    ("x", "flow", "cfg"),
    ("out",),
    _GRID_START
    + """
        uint n = at.z / H, r = at.z % H;
        ulong pixel = ulong(at.z) * W + at.y;
        float column = clamp(float(at.y) + flow[pixel * 2ul], 0.0f, float(W - 1u));
        float line = clamp(float(r) + flow[pixel * 2ul + 1ul], 0.0f, float(H - 1u));
        uint c0 = uint(column), r0 = uint(line);
        uint c1 = min(c0 + 1u, W - 1u), r1 = min(r0 + 1u, H - 1u);
        float fc = column - float(c0), fr = line - float(r0);
        ulong upper = (ulong(n) * H + r0) * W, lower = (ulong(n) * H + r1) * W;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            uint d = at.x * 4u + k;
            float a = float(x[(upper + c0) * C + d]) * (1.0f - fc) + float(x[(upper + c1) * C + d]) * fc;
            float b = float(x[(lower + c0) * C + d]) * (1.0f - fc) + float(x[(lower + c1) * C + d]) * fc;
            out[pixel * C + d] = T(a * (1.0f - fr) + b * fr);
        }
""",
)
