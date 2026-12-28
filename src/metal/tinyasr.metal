#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint FC_EPILOGUE [[function_constant(0)]];

static inline float tasr_softplus(float x) {
    return max(x, 0.0f) + log(1.0f + exp(-fabs(x)));
}

static inline float4 tasr_softplus4(float4 x) {
    return max(x, float4(0.0f)) + log(1.0f + exp(-fabs(x)));
}

static inline float tasr_swoosh_l(float v) {
    return tasr_softplus(v - 4.0f) - 0.08f * v - 0.035f;
}

static inline float4 tasr_swoosh_l4(float4 v) {
    return tasr_softplus4(v - 4.0f) - 0.08f * v - 0.035f;
}

static inline float tasr_swoosh_r(float v) {
    return tasr_softplus(v - 1.0f) - 0.08f * v - 0.3132617f;
}

static inline float4 tasr_swoosh_r4(float4 v) {
    return tasr_softplus4(v - 1.0f) - 0.08f * v - 0.3132617f;
}

static inline float tasr_silu(float v) {
    return v / (1.0f + exp(-v));
}

static inline float4 tasr_silu4(float4 v) {
    return v / (1.0f + exp(-v));
}

static inline float tasr_swash(float v) {
    return 0.25f * tasr_softplus(4.0f * v - 1.0f) - 0.08f * v - 0.07831542f;
}

static inline float4 tasr_swash4(float4 v) {
    return 0.25f * tasr_softplus4(4.0f * v - 1.0f) - 0.08f * v - 0.07831542f;
}

static inline float tasr_sigmoid(float v) {
    return 1.0f / (1.0f + exp(-v));
}

static inline float4 tasr_apply_act4(float4 v) {
    if (FC_EPILOGUE == 1u) return tasr_swoosh_l4(v);
    if (FC_EPILOGUE == 2u) return tasr_swoosh_r4(v);
    if (FC_EPILOGUE == 3u) return tasr_silu4(v);
    if (FC_EPILOGUE == 4u) return tasr_swash4(v);
    return v;
}

static inline float tasr_apply_act1(float v) {
    if (FC_EPILOGUE == 1u) return tasr_swoosh_l(v);
    if (FC_EPILOGUE == 2u) return tasr_swoosh_r(v);
    if (FC_EPILOGUE == 3u) return tasr_silu(v);
    if (FC_EPILOGUE == 4u) return tasr_swash(v);
    return v;
}

static inline half4 tasr_decode4(ushort w, half s) {
    ushort4 v = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu);
    return (as_type<half4>(v | 0x6400u) - 1032.0h) * s;
}

kernel void tasr_fbank_f32_to_f16(
    constant uint *cfg [[buffer(0)]],
    device const float *pcm [[buffer(1)]],
    device const float *window [[buffer(2)]],
    device const float *tw_re [[buffer(3)]],
    device const float *tw_im [[buffer(4)]],
    device const uint *mel_first [[buffer(5)]],
    device const uint *mel_len [[buffer(6)]],
    device const uint *mel_off [[buffer(7)]],
    device const float *mel_w [[buffer(8)]],
    device half *out [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n_frames = cfg[0];
    int n_samp = int(cfg[1]);
    uint frame_off = cfg[2];
    if (tg >= n_frames) return;

    threadgroup float s_w[400];
    threadgroup float s_re[256];
    threadgroup float s_im[256];
    threadgroup float s_pow[256];
    threadgroup float s_red[4];

    int start = int(frame_off + tg) * 160 + 80 - 200;
    float local_sum = 0.0f;
    for (uint j = tid; j < 400u; j += 128u) {
        int s = start + int(j);
        while (s < 0 || s >= n_samp) {
            s = (s < 0) ? (-s - 1) : (2 * n_samp - 1 - s);
        }
        float v = pcm[s];
        s_w[j] = v;
        local_sum += v;
    }
    float sg_sum = simd_sum(local_sum);
    if ((tid & 31u) == 0u) s_red[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_red[0] = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 400.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_red[0];

    for (uint j = tid; j < 400u; j += 128u) {
        s_w[j] -= mean;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = tid; k < 256u; k += 128u) {
        float re_v = 0.0f;
        float im_v = 0.0f;
        if (k < 200u) {
            uint e_idx = k * 2u;
            float ew = (e_idx == 0u) ? (s_w[0] - 0.97f * s_w[0]) : (s_w[e_idx] - 0.97f * s_w[e_idx - 1u]);
            float ow = s_w[e_idx + 1u] - 0.97f * s_w[e_idx];
            re_v = ew * window[e_idx];
            im_v = ow * window[e_idx + 1u];
        }
        uint rev = reverse_bits(k) >> 24;
        s_re[rev] = re_v;
        s_im[rev] = im_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint len = 2u; len <= 256u; len <<= 1) {
        uint half_len = len >> 1;
        uint grp = tid / half_len;
        uint k = tid - grp * half_len;
        uint a = grp * len + k;
        uint b = a + half_len;
        uint tw_idx = k * (512u / len);
        float c = tw_re[tw_idx];
        float d = tw_im[tw_idx];
        float rb = s_re[b], ib = s_im[b];
        float xr = rb * c - ib * d;
        float xi = rb * d + ib * c;
        float ra = s_re[a], ia = s_im[a];
        s_re[b] = ra - xr;
        s_im[b] = ia - xi;
        s_re[a] = ra + xr;
        s_im[a] = ia + xi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float x0 = s_re[0] + s_im[0];
        s_pow[0] = x0 * x0;
        s_pow[128] = s_re[128] * s_re[128] + s_im[128] * s_im[128];
    } else if (tid < 128u) {
        uint k = tid;
        uint nk = 256u - k;
        float zr = s_re[k], zi = s_im[k];
        float znr = s_re[nk], zni = s_im[nk];
        float er = 0.5f * (zr + znr);
        float ei = 0.5f * (zi - zni);
        float or_v = 0.5f * (zi + zni);
        float oi_v = 0.5f * (znr - zr);
        float c = tw_re[k];
        float s = tw_im[k];
        float tr = or_v * c - oi_v * s;
        float ti = or_v * s + oi_v * c;
        float ar = er + tr, ai = ei + ti;
        float br = er - tr, bi = ti - ei;
        s_pow[k] = ar * ar + ai * ai;
        s_pow[nk] = br * br + bi * bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 80u) {
        uint f0 = mel_first[tid];
        uint ml = mel_len[tid];
        uint mo = mel_off[tid];
        float e = 0.0f;
        for (uint i = 0u; i < ml; ++i) {
            e = fma(mel_w[mo + i], s_pow[f0 + i], e);
        }
        out[ulong(tg) * 80u + tid] = half(log(max(e, 1.1920929e-7f)));
    }
}

kernel void tasr_conv2d_3x3_direct(
    constant uint *cfg [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const half *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device half *y [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint t_in = cfg[0], f_in = cfg[1], cin = cfg[2], cout = cfg[3];
    uint st = cfg[4], sf = cfg[5], pf = cfg[6];
    uint t_out = cfg[7], f_out = cfg[8];
    uint co = gid.x, fo = gid.y, to = gid.z;
    if (co >= cout || fo >= f_out || to >= t_out) return;

    float acc = b[co];
    device const half *wrow = w + ulong(co) * (9u * cin);
    for (uint a = 0u; a < 3u; ++a) {
        uint tt = to * st + a;
        for (uint bb = 0u; bb < 3u; ++bb) {
            int ff = int(fo * sf + bb) - int(pf);
            if (ff >= 0 && ff < int(f_in)) {
                device const half *xp = x + (ulong(tt) * f_in + uint(ff)) * cin;
                device const half *wp = wrow + (a * 3u + bb) * cin;
                for (uint ci = 0u; ci < cin; ++ci) {
                    acc = fma(float(xp[ci]), float(wp[ci]), acc);
                }
            }
        }
    }
    acc = tasr_apply_act1(acc);
    y[(ulong(to) * f_out + fo) * cout + co] = half(acc);
}

kernel void tasr_im2col_3x3(
    constant uint *cfg [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device half *col [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint f_in = cfg[1], cin = cfg[2];
    uint st = cfg[4], sf = cfg[5], pf = cfg[6];
    uint t_out = cfg[7], f_out = cfg[8];
    uint ci = gid.x, fo = gid.y, to = gid.z;
    if (ci >= cin || fo >= f_out || to >= t_out) return;
    ulong row_off = (ulong(to) * f_out + fo) * (9u * cin);
    for (uint a = 0u; a < 3u; ++a) {
        uint tt = to * st + a;
        for (uint bb = 0u; bb < 3u; ++bb) {
            int ff = int(fo * sf + bb) - int(pf);
            half v = (ff >= 0 && ff < int(f_in)) ? x[(ulong(tt) * f_in + uint(ff)) * cin + ci] : half(0.0h);
            col[row_off + (a * 3u + bb) * cin + ci] = v;
        }
    }
}

kernel void tasr_convnext_dw7x7(
    constant uint *cfg [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const float *dw_w [[buffer(2)]],
    device const float *dw_b [[buffer(3)]],
    device half *y [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint tc = cfg[0], fw = cfg[1], c3 = cfg[2];
    uint c = gid.x, f = gid.y, t = gid.z;
    if (c >= c3 || f >= fw || t >= tc) return;
    float acc = dw_b[c];
    for (int dt = 0; dt < 7; ++dt) {
        int tt = int(t) + dt - 3;
        if (tt < 0 || tt >= int(tc)) continue;
        for (int df = 0; df < 7; ++df) {
            int ff = int(f) + df - 3;
            if (ff < 0 || ff >= int(fw)) continue;
            float wv = dw_w[ulong(dt * 7 + df) * c3 + c];
            float xv = float(x[(ulong(tt) * fw + uint(ff)) * c3 + c]);
            acc = fma(wv, xv, acc);
        }
    }
    y[(ulong(t) * fw + f) * c3 + c] = half(acc);
}

static inline void tasr_store_scalar_epilogue(
    float val, uint r, uint col, uint N, uint has_bias,
    float scale0, float scale1,
    device const float *Bias,
    device const half *AuxA,
    device const float *AuxB,
    device half *C,
    device half *C2)
{
    float v = has_bias ? (val + Bias[col]) : val;
    ulong off = ulong(r) * N + col;
    if (FC_EPILOGUE >= 1u && FC_EPILOGUE <= 4u) {
        C[off] = half(tasr_apply_act1(v));
    } else if (FC_EPILOGUE == 5u) {
        C[off] = half(float(C[off]) + v);
    } else if (FC_EPILOGUE == 6u) {
        float o = float(AuxA[off]);
        float cur = float(C[off]) + v;
        C[off] = half(o + (cur - o) * AuxB[col]);
    } else if (FC_EPILOGUE == 7u) {
        C[off] = half(float(AuxA[off]) + v);
    } else if (FC_EPILOGUE == 8u) {
        C[off] = half(v * scale0);
        C2[off] = half(v * scale1);
    } else {
        C[off] = half(v);
    }
}

static inline void tasr_gemm_epilogue_64x64(
    threadgroup float *sc,
    thread simdgroup_matrix<float, 8, 8> mc[16],
    device const float *Bias,
    device const half *AuxA,
    device const float *AuxB,
    device half *C,
    device half *C2,
    uint M, uint N, uint m0, uint n0, uint has_bias,
    float scale0, float scale1,
    uint sgr, uint sgc, uint r_a, uint q_a)
{
    uint cb = q_a * 16u;
    for (uint hm = 0u; hm < 2u; ++hm) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == hm) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_store(mc[i * 4u + j], sc + (i * 8u) * 64u + sgc * 32u + j * 8u, 64, 0, false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r = m0 + hm * 32u + r_a;
        if (r < M) {
            uint c0 = n0 + cb;
            if ((N & 3u) == 0u && c0 + 16u <= N) {
                threadgroup const float4 *sp = (threadgroup const float4 *)(sc + r_a * 64u + cb);
                float4 v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
                if (has_bias) {
                    device const float4 *bp = (device const float4 *)(Bias + c0);
                    v0 += bp[0]; v1 += bp[1]; v2 += bp[2]; v3 += bp[3];
                }
                ulong off = ulong(r) * N + c0;
                if (FC_EPILOGUE >= 1u && FC_EPILOGUE <= 4u) {
                    device half4 *dp = (device half4 *)(C + off);
                    dp[0] = half4(tasr_apply_act4(v0));
                    dp[1] = half4(tasr_apply_act4(v1));
                    dp[2] = half4(tasr_apply_act4(v2));
                    dp[3] = half4(tasr_apply_act4(v3));
                } else if (FC_EPILOGUE == 5u) {
                    device half4 *dp = (device half4 *)(C + off);
                    dp[0] = half4(float4(dp[0]) + v0);
                    dp[1] = half4(float4(dp[1]) + v1);
                    dp[2] = half4(float4(dp[2]) + v2);
                    dp[3] = half4(float4(dp[3]) + v3);
                } else if (FC_EPILOGUE == 6u) {
                    device half4 *dp = (device half4 *)(C + off);
                    device const half4 *op = (device const half4 *)(AuxA + off);
                    device const float4 *spb = (device const float4 *)(AuxB + c0);
                    float4 o0 = float4(op[0]), o1 = float4(op[1]), o2 = float4(op[2]), o3 = float4(op[3]);
                    dp[0] = half4(o0 + (float4(dp[0]) + v0 - o0) * spb[0]);
                    dp[1] = half4(o1 + (float4(dp[1]) + v1 - o1) * spb[1]);
                    dp[2] = half4(o2 + (float4(dp[2]) + v2 - o2) * spb[2]);
                    dp[3] = half4(o3 + (float4(dp[3]) + v3 - o3) * spb[3]);
                } else if (FC_EPILOGUE == 7u) {
                    device half4 *dp = (device half4 *)(C + off);
                    device const half4 *op = (device const half4 *)(AuxA + off);
                    dp[0] = half4(float4(op[0]) + v0);
                    dp[1] = half4(float4(op[1]) + v1);
                    dp[2] = half4(float4(op[2]) + v2);
                    dp[3] = half4(float4(op[3]) + v3);
                } else if (FC_EPILOGUE == 8u) {
                    device half4 *dp = (device half4 *)(C + off);
                    device half4 *dp2 = (device half4 *)(C2 + off);
                    dp[0] = half4(v0 * scale0); dp[1] = half4(v1 * scale0);
                    dp[2] = half4(v2 * scale0); dp[3] = half4(v3 * scale0);
                    dp2[0] = half4(v0 * scale1); dp2[1] = half4(v1 * scale1);
                    dp2[2] = half4(v2 * scale1); dp2[3] = half4(v3 * scale1);
                } else {
                    device half4 *dp = (device half4 *)(C + off);
                    dp[0] = half4(v0); dp[1] = half4(v1); dp[2] = half4(v2); dp[3] = half4(v3);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    uint col = c0 + j;
                    if (col < N) {
                        tasr_store_scalar_epilogue(sc[r_a * 64u + cb + j], r, col, N, has_bias,
                                                   scale0, scale1, Bias, AuxA, AuxB, C, C2);
                    }
                }
            }
        }
    }
}

static inline uint2 tasr_swizzle_mn(uint2 tgpig, uint M, uint N) {
    uint n_tiles = (N + 63u) >> 6;
    uint m_tiles = (M + 63u) >> 6;
    uint tile_id = tgpig.y * n_tiles + tgpig.x;
    uint strip_tiles = m_tiles << 3;
    uint strip = tile_id / strip_tiles;
    uint rem = tile_id - strip * strip_tiles;
    uint sw = min(8u, n_tiles - (strip << 3));
    uint m_tile = rem / sw;
    uint n_tile = (strip << 3) + (rem - m_tile * sw);
    return uint2(m_tile << 6, n_tile << 6);
}

kernel void tasr_gemm_f16_64x64(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const half *AuxA [[buffer(4)]],
    device const float *AuxB [[buffer(5)]],
    device half *C [[buffer(6)]],
    device half *C2 [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint2 mn = tasr_swizzle_mn(tgpig, M, N);
    uint m0 = mn.x, n0 = mn.y;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_a = tid >> 2, q_a = tid & 3u;
    uint im0 = r_a >> 3, im1 = im0 + 4u, ly_a = r_a & 7u;
    bool ok0 = (m0 + r_a < M), ok1 = (m0 + r_a + 32u < M);
    bool okw = (n0 + r_w < N);

    simdgroup_matrix<float, 8, 8> mc[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sb_base = (threadgroup half4 *)(sb + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sa0 = (threadgroup half4 *)(sa + (q_a * 8u + im0) * 64u + ly_a * 8u);
    threadgroup half4 *sa1 = (threadgroup half4 *)(sa + (q_a * 8u + im1) * 64u + ly_a * 8u);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        half4 w0 = half4(0.0h), w1 = half4(0.0h), w2 = half4(0.0h), w3 = half4(0.0h);
        if (okw) {
            device const half4 *wp = (device const half4 *)(W + ulong(n0 + r_w) * Kp + k0 + hi_w * 16u);
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
        }
        half4 a0a = half4(0.0h), a0b = half4(0.0h), a1a = half4(0.0h), a1b = half4(0.0h);
        uint ka = k0 + q_a * 8u;
        if (ka + 8u <= K) {
            if (ok0) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + r_a) * K + ka);
                a0a = ap[0]; a0b = ap[1];
            }
            if (ok1) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + r_a + 32u) * K + ka);
                a1a = ap[0]; a1b = ap[1];
            }
        } else {
            for (uint t = 0u; t < 4u; ++t) {
                if (ka + t < K) {
                    if (ok0) a0a[t] = A[ulong(m0 + r_a) * K + ka + t];
                    if (ok1) a1a[t] = A[ulong(m0 + r_a + 32u) * K + ka + t];
                }
                if (ka + 4u + t < K) {
                    if (ok0) a0b[t] = A[ulong(m0 + r_a) * K + ka + 4u + t];
                    if (ok1) a1b[t] = A[ulong(m0 + r_a + 32u) * K + ka + 4u + t];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sb_base[0] = w0; sb_base[1] = w1;
        sb_base[128] = w2; sb_base[129] = w3;
        sa0[0] = a0a; sa0[1] = a0b;
        sa1[0] = a1a; sa1[1] = a1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *pa = sa + sgr * 256u;
        threadgroup const half *pb = sb + sgc * 256u;
        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[4], mb[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], pb + j * 64u, 8, 0, true);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8, 0, false);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
            pa += 512u; pb += 512u;
        }
    }
    tasr_gemm_epilogue_64x64(smem, mc, Bias, AuxA, AuxB, C, C2, M, N, m0, n0, has_bias, scale0, scale1, sgr, sgc, r_a, q_a);
}

kernel void tasr_gemm_q4_64x64(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const uchar *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const float *Bias [[buffer(4)]],
    device const half *AuxA [[buffer(5)]],
    device const float *AuxB [[buffer(6)]],
    device half *C [[buffer(7)]],
    device half *C2 [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint ng = Kp >> 6;
    uint2 mn = tasr_swizzle_mn(tgpig, M, N);
    uint m0 = mn.x, n0 = mn.y;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint r_w = tid >> 1, hi_w = tid & 1u;
    uint in_w = r_w >> 3, lr_w = r_w & 7u;
    uint r_a = tid >> 2, q_a = tid & 3u;
    uint im0 = r_a >> 3, im1 = im0 + 4u, ly_a = r_a & 7u;
    bool ok0 = (m0 + r_a < M), ok1 = (m0 + r_a + 32u < M);
    bool okw = (n0 + r_w < N);

    simdgroup_matrix<float, 8, 8> mc[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[2048];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 64u * 32u;
    threadgroup half4 *sb_base = (threadgroup half4 *)(sb + (hi_w * 16u + in_w) * 64u + lr_w * 8u);
    threadgroup half4 *sa0 = (threadgroup half4 *)(sa + (q_a * 8u + im0) * 64u + ly_a * 8u);
    threadgroup half4 *sa1 = (threadgroup half4 *)(sa + (q_a * 8u + im1) * 64u + ly_a * 8u);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        half4 w0 = half4(0.0h), w1 = half4(0.0h), w2 = half4(0.0h), w3 = half4(0.0h);
        if (okw) {
            uint g = k0 >> 6;
            half s = Ws[ulong(n0 + r_w) * ng + g];
            ushort4 pk = *(device const ushort4 *)(Wq + ulong(n0 + r_w) * (Kp >> 1) + ((k0 + hi_w * 16u) >> 1));
            w0 = tasr_decode4(pk.x, s);
            w1 = tasr_decode4(pk.y, s);
            w2 = tasr_decode4(pk.z, s);
            w3 = tasr_decode4(pk.w, s);
        }
        half4 a0a = half4(0.0h), a0b = half4(0.0h), a1a = half4(0.0h), a1b = half4(0.0h);
        uint ka = k0 + q_a * 8u;
        if (ka + 8u <= K) {
            if (ok0) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + r_a) * K + ka);
                a0a = ap[0]; a0b = ap[1];
            }
            if (ok1) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + r_a + 32u) * K + ka);
                a1a = ap[0]; a1b = ap[1];
            }
        } else {
            for (uint t = 0u; t < 4u; ++t) {
                if (ka + t < K) {
                    if (ok0) a0a[t] = A[ulong(m0 + r_a) * K + ka + t];
                    if (ok1) a1a[t] = A[ulong(m0 + r_a + 32u) * K + ka + t];
                }
                if (ka + 4u + t < K) {
                    if (ok0) a0b[t] = A[ulong(m0 + r_a) * K + ka + 4u + t];
                    if (ok1) a1b[t] = A[ulong(m0 + r_a + 32u) * K + ka + 4u + t];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sb_base[0] = w0; sb_base[1] = w1;
        sb_base[128] = w2; sb_base[129] = w3;
        sa0[0] = a0a; sa0[1] = a0b;
        sa1[0] = a1a; sa1[1] = a1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *pa = sa + sgr * 256u;
        threadgroup const half *pb = sb + sgc * 256u;
        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[4], mb[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], pb + j * 64u, 8, 0, true);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], pa + i * 64u, 8, 0, false);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
            pa += 512u; pb += 512u;
        }
    }
    tasr_gemm_epilogue_64x64(smem, mc, Bias, AuxA, AuxB, C, C2, M, N, m0, n0, has_bias, scale0, scale1, sgr, sgc, r_a, q_a);
}

static inline void tasr_gemm_epilogue_32x32(
    threadgroup float *sc,
    thread simdgroup_matrix<float, 8, 8> mc[4],
    device const float *Bias,
    device const half *AuxA,
    device const float *AuxB,
    device half *C,
    device half *C2,
    uint M, uint N, uint m0, uint n0, uint has_bias,
    float scale0, float scale1,
    uint sgr, uint sgc, uint tid)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[i * 2u + j], sc + (sgr * 16u + i * 8u) * 32u + sgc * 16u + j * 8u, 32, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r_loc = tid >> 2;
    uint c_loc = (tid & 3u) * 8u;
    uint r = m0 + r_loc;
    if (r < M) {
        uint c0 = n0 + c_loc;
        if ((N & 3u) == 0u && c0 + 8u <= N) {
            threadgroup const float4 *sp = (threadgroup const float4 *)(sc + r_loc * 32u + c_loc);
            float4 v0 = sp[0], v1 = sp[1];
            if (has_bias) {
                device const float4 *bp = (device const float4 *)(Bias + c0);
                v0 += bp[0]; v1 += bp[1];
            }
            ulong off = ulong(r) * N + c0;
            if (FC_EPILOGUE >= 1u && FC_EPILOGUE <= 4u) {
                device half4 *dp = (device half4 *)(C + off);
                dp[0] = half4(tasr_apply_act4(v0));
                dp[1] = half4(tasr_apply_act4(v1));
            } else if (FC_EPILOGUE == 5u) {
                device half4 *dp = (device half4 *)(C + off);
                dp[0] = half4(float4(dp[0]) + v0);
                dp[1] = half4(float4(dp[1]) + v1);
            } else if (FC_EPILOGUE == 6u) {
                device half4 *dp = (device half4 *)(C + off);
                device const half4 *op = (device const half4 *)(AuxA + off);
                device const float4 *spb = (device const float4 *)(AuxB + c0);
                float4 o0 = float4(op[0]), o1 = float4(op[1]);
                dp[0] = half4(o0 + (float4(dp[0]) + v0 - o0) * spb[0]);
                dp[1] = half4(o1 + (float4(dp[1]) + v1 - o1) * spb[1]);
            } else if (FC_EPILOGUE == 7u) {
                device half4 *dp = (device half4 *)(C + off);
                device const half4 *op = (device const half4 *)(AuxA + off);
                dp[0] = half4(float4(op[0]) + v0);
                dp[1] = half4(float4(op[1]) + v1);
            } else if (FC_EPILOGUE == 8u) {
                device half4 *dp = (device half4 *)(C + off);
                device half4 *dp2 = (device half4 *)(C2 + off);
                dp[0] = half4(v0 * scale0); dp[1] = half4(v1 * scale0);
                dp2[0] = half4(v0 * scale1); dp2[1] = half4(v1 * scale1);
            } else {
                device half4 *dp = (device half4 *)(C + off);
                dp[0] = half4(v0); dp[1] = half4(v1);
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = c0 + j;
                if (col < N) {
                    tasr_store_scalar_epilogue(sc[r_loc * 32u + c_loc + j], r, col, N, has_bias,
                                               scale0, scale1, Bias, AuxA, AuxB, C, C2);
                }
            }
        }
    }
}

kernel void tasr_gemm_f16_32x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const half *AuxA [[buffer(4)]],
    device const float *AuxB [[buffer(5)]],
    device half *C [[buffer(6)]],
    device half *C2 [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint m0 = tgpig.y * 32u, n0 = tgpig.x * 32u;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint row = tid >> 2;
    uint q = tid & 3u;
    bool oka = (m0 + row < M), okw = (n0 + row < N);

    simdgroup_matrix<float, 8, 8> mc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1024];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 32u * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint ka = k0 + q * 8u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (oka) {
            if (ka + 8u <= K) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + row) * K + ka);
                a0 = ap[0]; a1 = ap[1];
            } else {
                for (uint t = 0u; t < 4u; ++t) {
                    if (ka + t < K) a0[t] = A[ulong(m0 + row) * K + ka + t];
                    if (ka + 4u + t < K) a1[t] = A[ulong(m0 + row) * K + ka + 4u + t];
                }
            }
        }
        half4 w0 = half4(0.0h), w1 = half4(0.0h);
        if (okw) {
            device const half4 *wp = (device const half4 *)(W + ulong(n0 + row) * Kp + ka);
            w0 = wp[0]; w1 = wp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4 *)(sa + row * 32u + q * 8u) = a0;
        *(threadgroup half4 *)(sa + row * 32u + q * 8u + 4u) = a1;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u) = w0;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u + 4u) = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[2];
            simdgroup_load(ma[0], sa + (sgr * 16u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(ma[1], sa + (sgr * 16u + 8u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(mb[0], sb + (sgc * 16u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_load(mb[1], sb + (sgc * 16u + 8u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
        }
    }
    tasr_gemm_epilogue_32x32(smem, mc, Bias, AuxA, AuxB, C, C2, M, N, m0, n0, has_bias, scale0, scale1, sgr, sgc, tid);
}

kernel void tasr_gemm_q4_32x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const uchar *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const float *Bias [[buffer(4)]],
    device const half *AuxA [[buffer(5)]],
    device const float *AuxB [[buffer(6)]],
    device half *C [[buffer(7)]],
    device half *C2 [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint ng = Kp >> 6;
    uint m0 = tgpig.y * 32u, n0 = tgpig.x * 32u;
    uint sgr = simd >> 1, sgc = simd & 1u;

    uint row = tid >> 2;
    uint q = tid & 3u;
    bool oka = (m0 + row < M), okw = (n0 + row < N);

    simdgroup_matrix<float, 8, 8> mc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1024];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 32u * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint ka = k0 + q * 8u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (oka) {
            if (ka + 8u <= K) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + row) * K + ka);
                a0 = ap[0]; a1 = ap[1];
            } else {
                for (uint t = 0u; t < 4u; ++t) {
                    if (ka + t < K) a0[t] = A[ulong(m0 + row) * K + ka + t];
                    if (ka + 4u + t < K) a1[t] = A[ulong(m0 + row) * K + ka + 4u + t];
                }
            }
        }
        half4 w0 = half4(0.0h), w1 = half4(0.0h);
        if (okw) {
            half s = Ws[ulong(n0 + row) * ng + (k0 >> 6)];
            ushort2 pk = *(device const ushort2 *)(Wq + ulong(n0 + row) * (Kp >> 1) + (ka >> 1));
            w0 = tasr_decode4(pk.x, s);
            w1 = tasr_decode4(pk.y, s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4 *)(sa + row * 32u + q * 8u) = a0;
        *(threadgroup half4 *)(sa + row * 32u + q * 8u + 4u) = a1;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u) = w0;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u + 4u) = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[2];
            simdgroup_load(ma[0], sa + (sgr * 16u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(ma[1], sa + (sgr * 16u + 8u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(mb[0], sb + (sgc * 16u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_load(mb[1], sb + (sgc * 16u + 8u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
        }
    }
    tasr_gemm_epilogue_32x32(smem, mc, Bias, AuxA, AuxB, C, C2, M, N, m0, n0, has_bias, scale0, scale1, sgr, sgc, tid);
}

kernel void tasr_gemm_f16_16x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device const half *AuxA [[buffer(4)]],
    device const float *AuxB [[buffer(5)]],
    device half *C [[buffer(6)]],
    device half *C2 [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint m0 = tgpig.y * 16u, n0 = tgpig.x * 32u;

    simdgroup_matrix<float, 8, 8> mc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[512];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 16u * 16u;

    uint ar = tid >> 1, aq = tid & 1u;
    bool oka = (m0 + ar < M), okw = (n0 + tid < N);

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        uint ka = k0 + aq * 8u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (oka) {
            if (ka + 8u <= K) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + ar) * K + ka);
                a0 = ap[0]; a1 = ap[1];
            } else {
                for (uint t = 0u; t < 4u; ++t) {
                    if (ka + t < K) a0[t] = A[ulong(m0 + ar) * K + ka + t];
                    if (ka + 4u + t < K) a1[t] = A[ulong(m0 + ar) * K + ka + 4u + t];
                }
            }
        }
        half4 w0 = half4(0.0h), w1 = half4(0.0h), w2 = half4(0.0h), w3 = half4(0.0h);
        if (okw) {
            device const half4 *wp = (device const half4 *)(W + ulong(n0 + tid) * Kp + k0);
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
        }
        *(threadgroup half4 *)(sa + ar * 16u + aq * 8u) = a0;
        *(threadgroup half4 *)(sa + ar * 16u + aq * 8u + 4u) = a1;
        *(threadgroup half4 *)(sb + tid * 16u) = w0;
        *(threadgroup half4 *)(sb + tid * 16u + 4u) = w1;
        *(threadgroup half4 *)(sb + tid * 16u + 8u) = w2;
        *(threadgroup half4 *)(sb + tid * 16u + 12u) = w3;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 2u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[4];
            simdgroup_load(ma[0], sa + ik * 8u, 16, 0, false);
            simdgroup_load(ma[1], sa + 8u * 16u + ik * 8u, 16, 0, false);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(mb[j], sb + (j * 8u) * 16u + ik * 8u, 16, 0, true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(mc[i * 4u + j], smem + (i * 8u) * 32u + j * 8u, 32, 0, false);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint col = n0 + tid;
    if (col < N) {
        for (uint ri = 0u; ri < 16u; ++ri) {
            uint r = m0 + ri;
            if (r < M) {
                tasr_store_scalar_epilogue(smem[ri * 32u + tid], r, col, N, has_bias,
                                           scale0, scale1, Bias, AuxA, AuxB, C, C2);
            }
        }
    }
}

kernel void tasr_gemm_q4_16x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const uchar *Wq [[buffer(2)]],
    device const half *Ws [[buffer(3)]],
    device const float *Bias [[buffer(4)]],
    device const half *AuxA [[buffer(5)]],
    device const float *AuxB [[buffer(6)]],
    device half *C [[buffer(7)]],
    device half *C2 [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    float scale0 = as_type<float>(cfg[5]);
    float scale1 = as_type<float>(cfg[6]);
    uint ng = Kp >> 6;
    uint m0 = tgpig.y * 16u, n0 = tgpig.x * 32u;

    simdgroup_matrix<float, 8, 8> mc[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[512];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 16u * 16u;

    uint ar = tid >> 1, aq = tid & 1u;
    bool oka = (m0 + ar < M), okw = (n0 + tid < N);

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        uint ka = k0 + aq * 8u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (oka) {
            if (ka + 8u <= K) {
                device const half4 *ap = (device const half4 *)(A + ulong(m0 + ar) * K + ka);
                a0 = ap[0]; a1 = ap[1];
            } else {
                for (uint t = 0u; t < 4u; ++t) {
                    if (ka + t < K) a0[t] = A[ulong(m0 + ar) * K + ka + t];
                    if (ka + 4u + t < K) a1[t] = A[ulong(m0 + ar) * K + ka + 4u + t];
                }
            }
        }
        half4 w0 = half4(0.0h), w1 = half4(0.0h), w2 = half4(0.0h), w3 = half4(0.0h);
        if (okw) {
            half s = Ws[ulong(n0 + tid) * ng + (k0 >> 6)];
            ushort4 pk = *(device const ushort4 *)(Wq + ulong(n0 + tid) * (Kp >> 1) + (k0 >> 1));
            w0 = tasr_decode4(pk.x, s);
            w1 = tasr_decode4(pk.y, s);
            w2 = tasr_decode4(pk.z, s);
            w3 = tasr_decode4(pk.w, s);
        }
        *(threadgroup half4 *)(sa + ar * 16u + aq * 8u) = a0;
        *(threadgroup half4 *)(sa + ar * 16u + aq * 8u + 4u) = a1;
        *(threadgroup half4 *)(sb + tid * 16u) = w0;
        *(threadgroup half4 *)(sb + tid * 16u + 4u) = w1;
        *(threadgroup half4 *)(sb + tid * 16u + 8u) = w2;
        *(threadgroup half4 *)(sb + tid * 16u + 12u) = w3;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 2u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[4];
            simdgroup_load(ma[0], sa + ik * 8u, 16, 0, false);
            simdgroup_load(ma[1], sa + 8u * 16u + ik * 8u, 16, 0, false);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(mb[j], sb + (j * 8u) * 16u + ik * 8u, 16, 0, true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(mc[i * 4u + j], ma[i], mb[j], mc[i * 4u + j]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(mc[i * 4u + j], smem + (i * 8u) * 32u + j * 8u, 32, 0, false);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint col = n0 + tid;
    if (col < N) {
        for (uint ri = 0u; ri < 16u; ++ri) {
            uint r = m0 + ri;
            if (r < M) {
                tasr_store_scalar_epilogue(smem[ri * 32u + tid], r, col, N, has_bias,
                                           scale0, scale1, Bias, AuxA, AuxB, C, C2);
            }
        }
    }
}

kernel void tasr_gemm_f16_to_f32_32x32(
    constant uint *cfg [[buffer(0)]],
    device const half *A [[buffer(1)]],
    device const half *W [[buffer(2)]],
    device const float *Bias [[buffer(3)]],
    device float *C [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint M = cfg[0], N = cfg[1], K = cfg[2], Kp = cfg[3], has_bias = cfg[4];
    uint m0 = tgpig.y * 32u, n0 = tgpig.x * 32u;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint row = tid >> 2, q = tid & 3u;
    bool oka = (m0 + row < M), okw = (n0 + row < N);

    simdgroup_matrix<float, 8, 8> mc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1024];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 32u * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint ka = k0 + q * 8u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (oka && ka + 8u <= K) {
            device const half4 *ap = (device const half4 *)(A + ulong(m0 + row) * K + ka);
            a0 = ap[0]; a1 = ap[1];
        } else if (oka) {
            for (uint t = 0u; t < 4u; ++t) {
                if (ka + t < K) a0[t] = A[ulong(m0 + row) * K + ka + t];
                if (ka + 4u + t < K) a1[t] = A[ulong(m0 + row) * K + ka + 4u + t];
            }
        }
        half4 w0 = half4(0.0h), w1 = half4(0.0h);
        if (okw) {
            device const half4 *wp = (device const half4 *)(W + ulong(n0 + row) * Kp + ka);
            w0 = wp[0]; w1 = wp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4 *)(sa + row * 32u + q * 8u) = a0;
        *(threadgroup half4 *)(sa + row * 32u + q * 8u + 4u) = a1;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u) = w0;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u + 4u) = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[2];
            simdgroup_load(ma[0], sa + (sgr * 16u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(ma[1], sa + (sgr * 16u + 8u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(mb[0], sb + (sgc * 16u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_load(mb[1], sb + (sgc * 16u + 8u) * 32u + ik * 8u, 32, 0, true);
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[i * 2u + j], smem + (sgr * 16u + i * 8u) * 32u + sgc * 16u + j * 8u, 32, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r_loc = tid >> 2, c_loc = (tid & 3u) * 8u;
    uint r = m0 + r_loc;
    if (r < M) {
        for (uint j = 0u; j < 8u; ++j) {
            uint col = n0 + c_loc + j;
            if (col < N) {
                float v = smem[r_loc * 32u + c_loc + j];
                if (has_bias) v += Bias[col];
                C[ulong(r) * N + col] = v;
            }
        }
    }
}

kernel void tasr_zipf_attn_weights(
    constant uint *cfg [[buffer(0)]],
    device const half *qkp [[buffer(1)]],
    device const half *pos [[buffer(2)]],
    device half *wts [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], H = cfg[1], qd = cfg[2], pd = cfg[3];
    uint qdim = H * qd;
    uint pdim = H * pd;
    uint w_stride = 2u * qdim + pdim;
    uint i = tg.x;
    uint h = tg.y;
    if (i >= T || h >= H) return;

    device const half *qi_ptr = qkp + ulong(i) * w_stride + h * qd;
    device const half *pi_ptr = qkp + ulong(i) * w_stride + 2u * qdim + h * pd;
    float4 q_reg[16];
    uint qd4 = qd >> 2;
    for (uint c = 0u; c < qd4; ++c) q_reg[c] = float4(*(device const half4 *)(qi_ptr + c * 4u));
    float p_reg[16];
    for (uint c = 0u; c < pd; ++c) p_reg[c] = float(pi_ptr[c]);

    threadgroup float s_red[4];
    threadgroup float s_sc[2048];
    uint n0 = T - 1u - i;

    if (T <= 2048u) {
        float lmax = -1e30f;
        for (uint j = tid; j < T; j += 128u) {
            device const half *kj_ptr = qkp + ulong(j) * w_stride + qdim + h * qd;
            device const half *pj_ptr = pos + ulong(n0 + j) * pdim + h * pd;
            float s = 0.0f;
            for (uint c = 0u; c < qd4; ++c) s += dot(q_reg[c], float4(*(device const half4 *)(kj_ptr + c * 4u)));
            for (uint c = 0u; c < pd; ++c) s = fma(p_reg[c], float(pj_ptr[c]), s);
            s_sc[j] = s;
            lmax = max(lmax, s);
        }
        float smax = simd_max(lmax);
        if ((tid & 31u) == 0u) s_red[sg] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_red[0] = max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_red[0];

        float lsum = 0.0f;
        for (uint j = tid; j < T; j += 128u) {
            float e = exp(s_sc[j] - gmax);
            s_sc[j] = e;
            lsum += e;
        }
        float ssum = simd_sum(lsum);
        if ((tid & 31u) == 0u) s_red[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_red[0] = 1.0f / (s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_z = s_red[0];

        device half *out_row = wts + (ulong(h) * T + i) * T;
        for (uint j = tid; j < T; j += 128u) {
            out_row[j] = half(s_sc[j] * inv_z);
        }
    } else {
        float lmax = -1e30f;
        for (uint j = tid; j < T; j += 128u) {
            device const half *kj_ptr = qkp + ulong(j) * w_stride + qdim + h * qd;
            device const half *pj_ptr = pos + ulong(n0 + j) * pdim + h * pd;
            float s = 0.0f;
            for (uint c = 0u; c < qd4; ++c) s += dot(q_reg[c], float4(*(device const half4 *)(kj_ptr + c * 4u)));
            for (uint c = 0u; c < pd; ++c) s = fma(p_reg[c], float(pj_ptr[c]), s);
            lmax = max(lmax, s);
        }
        float smax = simd_max(lmax);
        if ((tid & 31u) == 0u) s_red[sg] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_red[0] = max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_red[0];

        float lsum = 0.0f;
        device half *out_row = wts + (ulong(h) * T + i) * T;
        for (uint j = tid; j < T; j += 128u) {
            device const half *kj_ptr = qkp + ulong(j) * w_stride + qdim + h * qd;
            device const half *pj_ptr = pos + ulong(n0 + j) * pdim + h * pd;
            float s = 0.0f;
            for (uint c = 0u; c < qd4; ++c) s += dot(q_reg[c], float4(*(device const half4 *)(kj_ptr + c * 4u)));
            for (uint c = 0u; c < pd; ++c) s = fma(p_reg[c], float(pj_ptr[c]), s);
            float e = exp(s - gmax);
            out_row[j] = half(e);
            lsum += e;
        }
        float ssum = simd_sum(lsum);
        if ((tid & 31u) == 0u) s_red[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_red[0] = 1.0f / (s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_z = s_red[0];
        for (uint j = tid; j < T; j += 128u) {
            out_row[j] = half(float(out_row[j]) * inv_z);
        }
    }
}

kernel void tasr_zipf_attn_wv(
    constant uint *cfg [[buffer(0)]],
    device const half *wts [[buffer(1)]],
    device const half *v [[buffer(2)]],
    device half *out [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint T = cfg[0], TK = cfg[1], H = cfg[2], vd = cfg[3];
    uint vdim = H * vd;
    uint q0 = tg.x * 8u;
    uint h = tg.y;
    if (h >= H) return;
    uint r_loc = tid >> 4;
    uint c = tid & 15u;
    uint qr = q0 + r_loc;

    threadgroup half s_w[8][32];
    threadgroup half s_v[32][16];
    float acc = 0.0f;

    device const half *w_base = wts + (ulong(h) * T + min(qr, T - 1u)) * TK;
    for (uint k0 = 0u; k0 < TK; k0 += 32u) {
        if (qr < T) {
            uint k1 = k0 + c * 2u;
            s_w[r_loc][c * 2u] = (k1 < TK) ? w_base[k1] : half(0.0h);
            s_w[r_loc][c * 2u + 1u] = (k1 + 1u < TK) ? w_base[k1 + 1u] : half(0.0h);
        } else {
            s_w[r_loc][c * 2u] = half(0.0h);
            s_w[r_loc][c * 2u + 1u] = half(0.0h);
        }
        for (uint t = r_loc; t < 32u; t += 8u) {
            uint kt = k0 + t;
            s_v[t][c] = (kt < TK && c < vd) ? v[ulong(kt) * vdim + h * vd + c] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qr < T && c < vd) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 32u; ++t) {
                acc = fma(float(s_w[r_loc][t]), float(s_v[t][c]), acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qr < T && c < vd) {
        out[ulong(qr) * vdim + h * vd + c] = half(acc);
    }
}

kernel void tasr_zipf_nonlin_wv_gate(
    constant uint *cfg [[buffer(0)]],
    device const half *w0 [[buffer(1)]],
    device const half *z [[buffer(2)]],
    device half *out [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], TK = cfg[1], hid = cfg[2];
    uint m0 = tgpig.y * 32u, n0 = tgpig.x * 32u;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint row = tid >> 2, q = tid & 3u;

    simdgroup_matrix<float, 8, 8> mc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1024];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 32u * 32u;

    for (uint k0 = 0u; k0 < TK; k0 += 32u) {
        uint ka = k0 + q * 8u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (m0 + row < T) {
            if ((TK & 3u) == 0u && ka + 8u <= TK) {
                device const half4 *ap = (device const half4 *)(w0 + ulong(m0 + row) * TK + ka);
                a0 = ap[0]; a1 = ap[1];
            } else {
                for (uint t = 0u; t < 4u; ++t) {
                    if (ka + t < TK) a0[t] = w0[ulong(m0 + row) * TK + ka + t];
                    if (ka + 4u + t < TK) a1[t] = w0[ulong(m0 + row) * TK + ka + 4u + t];
                }
            }
        }
        uint kb = k0 + row;
        uint nb = n0 + q * 8u;
        half4 b0 = half4(0.0h), b1 = half4(0.0h);
        if (kb < TK) {
            ulong zrow = ulong(kb) * (3u * hid);
            if ((hid & 3u) == 0u && nb + 8u <= hid) {
                device const half4 *sp = (device const half4 *)(z + zrow + nb);
                device const half4 *vp = (device const half4 *)(z + zrow + hid + nb);
                b0 = half4(float4(vp[0]) * tanh(float4(sp[0])));
                b1 = half4(float4(vp[1]) * tanh(float4(sp[1])));
            } else {
                for (uint t = 0u; t < 4u; ++t) {
                    if (nb + t < hid) b0[t] = half(float(z[zrow + hid + nb + t]) * tanh(float(z[zrow + nb + t])));
                    if (nb + 4u + t < hid) b1[t] = half(float(z[zrow + hid + nb + 4u + t]) * tanh(float(z[zrow + nb + 4u + t])));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4 *)(sa + row * 32u + q * 8u) = a0;
        *(threadgroup half4 *)(sa + row * 32u + q * 8u + 4u) = a1;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u) = b0;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u + 4u) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[2];
            simdgroup_load(ma[0], sa + (sgr * 16u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(ma[1], sa + (sgr * 16u + 8u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(mb[0], sb + (ik * 8u) * 32u + sgc * 16u, 32, 0, false);
            simdgroup_load(mb[1], sb + (ik * 8u) * 32u + sgc * 16u + 8u, 32, 0, false);
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[i * 2u + j], smem + (sgr * 16u + i * 8u) * 32u + sgc * 16u + j * 8u, 32, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r_loc = tid >> 2, c_loc = (tid & 3u) * 8u;
    uint r = m0 + r_loc;
    if (r < T) {
        ulong zrow = ulong(r) * (3u * hid) + 2u * hid;
        for (uint j = 0u; j < 8u; ++j) {
            uint col = n0 + c_loc + j;
            if (col < hid) {
                float gv = float(z[zrow + col]);
                out[ulong(r) * hid + col] = half(smem[r_loc * 32u + c_loc + j] * gv);
            }
        }
    }
}

kernel void tasr_zipf_glu_conv_dw_swooshr(
    constant uint *cfg [[buffer(0)]],
    device const half *z [[buffer(1)]],
    device const float *causal_w [[buffer(2)]],
    device const float *causal_b [[buffer(3)]],
    device const float *chunk_w [[buffer(4)]],
    device const float *chunk_b [[buffer(5)]],
    device const float *edge_scale [[buffer(6)]],
    device half *out [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    uint T = cfg[0], D = cfg[1], K = cfg[2];
    uint lp = K >> 1;
    uint half_k = lp + 1u;
    uint c = tg.x * 32u + ltid.x;
    uint t0 = tg.y * 32u;

    threadgroup half s_g[64][32];
    uint total_rows = 32u + 2u * lp;
    for (uint r = ltid.y; r < total_rows; r += 4u) {
        int ti = int(t0) + int(r) - int(lp);
        half gv = half(0.0h);
        if (c < D && ti >= 0 && ti < int(T)) {
            ulong off = ulong(ti) * (2u * D) + c;
            float a = float(z[off]);
            float b = float(z[off + D]);
            gv = half(a * tasr_sigmoid(b));
        }
        s_g[r][ltid.x] = gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c >= D) return;
    float cb = causal_b[c];
    float kb = chunk_b[c];
    float cw_r[16];
    for (uint u = 0u; u < half_k; ++u) cw_r[u] = causal_w[ulong(u) * D + c];

    for (uint dt = ltid.y; dt < 32u; dt += 4u) {
        uint i = t0 + dt;
        if (i >= T) continue;
        float a = cb;
        for (uint u = 0u; u < half_k; ++u) {
            a = fma(cw_r[u], float(s_g[dt + u][ltid.x]), a);
        }
        float b = kb;
        for (uint u = 0u; u < K; ++u) {
            b = fma(chunk_w[ulong(u) * D + c], float(s_g[dt + u][ltid.x]), b);
        }
        float mult = 1.0f;
        if (i < K) mult += edge_scale[ulong(i) * D + c];
        if (i + K >= T) mult += edge_scale[ulong(K + i + K - T) * D + c];
        float v = fma(b, mult, a);
        out[ulong(i) * D + c] = half(tasr_swoosh_r(v));
    }
}

kernel void tasr_zipf_biasnorm_bypass(
    constant uint *cfg [[buffer(0)]],
    device half *x [[buffer(1)]],
    device const half *orig [[buffer(2)]],
    device const float *bn_bias [[buffer(3)]],
    device const float *bypass_s [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], D = cfg[1], mode = cfg[2];
    float bn_scale = as_type<float>(cfg[3]);
    if (tg >= T) return;

    device half *xr = x + ulong(tg) * D;
    float lsum = 0.0f;
    for (uint c = tid; c < D; c += 128u) {
        float diff = float(xr[c]) - bn_bias[c];
        lsum = fma(diff, diff, lsum);
    }
    threadgroup float s_red[4];
    float ssum = simd_sum(lsum);
    if ((tid & 31u) == 0u) s_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ms = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D);
        s_red[0] = bn_scale * rsqrt(max(ms, 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = s_red[0];

    if (mode == 0u) {
        device const half *orr = orig + ulong(tg) * D;
        for (uint c = tid; c < D; c += 128u) {
            float xn = float(xr[c]) * s;
            float o = float(orr[c]);
            xr[c] = half(o + (xn - o) * bypass_s[c]);
        }
    } else {
        for (uint c = tid; c < D; c += 128u) {
            xr[c] = half(float(xr[c]) * s + bypass_s[c]);
        }
    }
}

kernel void tasr_zipf_convert_channels(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device half *dst [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], d_in = cfg[1], d_out = cfg[2];
    uint c = gid.x, i = gid.y;
    if (c >= d_out || i >= T) return;
    dst[ulong(i) * d_out + c] = (c < d_in) ? src[ulong(i) * d_in + c] : half(0.0h);
}

kernel void tasr_zipf_downsample(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device half *dst [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], D = cfg[1], ds = cfg[2], DT = cfg[3];
    uint c = gid.x, i = gid.y;
    if (c >= D || i >= DT) return;
    float acc = 0.0f;
    for (uint k = 0u; k < ds; ++k) {
        uint s = min(i * ds + k, T - 1u);
        acc = fma(w[k], float(src[ulong(s) * D + c]), acc);
    }
    dst[ulong(i) * D + c] = half(acc);
}

kernel void tasr_zipf_upsample_bypass(
    constant uint *cfg [[buffer(0)]],
    device const half *orig [[buffer(1)]],
    device const half *down_y [[buffer(2)]],
    device const float *combine [[buffer(3)]],
    device half *dst [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], D = cfg[1], ds = cfg[2];
    uint c = gid.x, i = gid.y;
    if (c >= D || i >= T) return;
    float o = float(orig[ulong(i) * D + c]);
    float u = float(down_y[ulong(i / ds) * D + c]);
    dst[ulong(i) * D + c] = half(o + (u - o) * combine[c]);
}

kernel void tasr_zipf_copy_slice(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device half *dst [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], src_d = cfg[1], dst_d = cfg[2], src_c0 = cfg[3], dst_c0 = cfg[4], width = cfg[5];
    uint c = gid.x, i = gid.y;
    if (c >= width || i >= T) return;
    dst[ulong(i) * dst_d + dst_c0 + c] = src[ulong(i) * src_d + src_c0 + c];
}

kernel void tasr_f16_to_f32(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint n = cfg[0];
    if (gid < n) dst[gid] = float(src[gid]);
}

kernel void tasr_zap_pad_lang_scale(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device const float *lang_vec [[buffer(2)]],
    device half *dst [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint tc = cfg[0], t_pad = cfg[1], d0 = cfg[2];
    uint c = gid.x, i = gid.y;
    if (c >= d0 || i >= t_pad) return;
    uint si = min(i, tc - 1u);
    float v = float(src[ulong(si) * d0 + c]) * 0.15f + lang_vec[c];
    dst[ulong(i) * d0 + c] = half(v);
}

kernel void tasr_zap_rmsnorm(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device half *dst [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], D = cfg[1];
    float scale = as_type<float>(cfg[2]);
    float eps2 = as_type<float>(cfg[3]);
    if (tg >= T) return;

    device const half *sr = src + ulong(tg) * D;
    device half *dr = dst + ulong(tg) * D;
    float lsum = 0.0f;
    for (uint c = tid; c < D; c += 128u) {
        float v = float(sr[c]);
        lsum = fma(v, v, lsum);
    }
    threadgroup float s_red[4];
    float ssum = simd_sum(lsum);
    if ((tid & 31u) == 0u) s_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ms = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D);
        s_red[0] = scale * rsqrt(ms + eps2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mult = s_red[0];
    for (uint c = tid; c < D; c += 128u) {
        dr[c] = half(float(sr[c]) * mult);
    }
}

kernel void tasr_zap_vg_gate_wm(
    constant uint *cfg [[buffer(0)]],
    device const half *vg [[buffer(1)]],
    device const float *wm_w [[buffer(2)]],
    device half *v_gated [[buffer(3)]],
    device half *g_out_sig [[buffer(4)]],
    device half *wm_out [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint T = cfg[0], vdim = cfg[1];
    uint c = gid;
    if (c >= vdim) return;
    float ww = wm_w[c];
    float cumsum = 0.0f;
    for (uint i = 0u; i < T; ++i) {
        ulong off = ulong(i) * (3u * vdim) + c;
        float vv = float(vg[off]);
        float gi = tasr_sigmoid(float(vg[off + vdim]));
        float go = tasr_sigmoid(float(vg[off + 2u * vdim]));
        float vgv = vv * gi;
        cumsum += vgv;
        v_gated[ulong(i) * vdim + c] = half(vgv);
        g_out_sig[ulong(i) * vdim + c] = half(go);
        wm_out[ulong(i) * vdim + c] = half(cumsum * (1.0f / float(i + 1u)) * ww);
    }
}

kernel void tasr_zap_attn_scores(
    constant uint *cfg [[buffer(0)]],
    device const half *qkp [[buffer(1)]],
    device const half *rwb [[buffer(2)]],
    device half *wts [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], H = cfg[1], qd = cfg[2], pd = cfg[3];
    uint chunk_s = cfg[4], left_chunks = cfg[5];
    uint qdim = H * qd;
    uint qkp_dim = 2u * qdim + H * pd;
    uint n_lags = 2u * T - 1u;
    uint i = tg.x, h = tg.y;
    if (i >= T || h >= H) return;

    float k_scale = rsqrt(float(qd));
    device const half *qi_ptr = qkp + ulong(i) * qkp_dim + h * qd;
    device const half *pi_ptr = qkp + ulong(i) * qkp_dim + 2u * qdim + h * pd;
    float4 q_reg[16];
    uint qd4 = qd >> 2;
    for (uint c = 0u; c < qd4; ++c) q_reg[c] = float4(*(device const half4 *)(qi_ptr + c * 4u)) * k_scale;
    float p_reg[16];
    for (uint c = 0u; c < pd; ++c) p_reg[c] = float(pi_ptr[c]);

    uint lo_j = 0u, hi_j = T;
    if (chunk_s > 0u) {
        uint tc = i / chunk_s;
        uint lo_c = (tc > left_chunks) ? (tc - left_chunks) : 0u;
        lo_j = lo_c * chunk_s;
        hi_j = min((tc + 1u) * chunk_s, T);
    }

    threadgroup float s_red[4];
    threadgroup float s_sc[2048];
    uint n0 = T - 1u - i;
    device const half *rwb_h = rwb + ulong(h * pd) * n_lags;

    float lmax = -1e30f;
    for (uint j = tid; j < T; j += 128u) {
        float s;
        if (j < lo_j || j >= hi_j) {
            s = -1000.0f;
        } else {
            device const half *kj_ptr = qkp + ulong(j) * qkp_dim + qdim + h * qd;
            s = 0.0f;
            for (uint c = 0u; c < qd4; ++c) s += dot(q_reg[c], float4(*(device const half4 *)(kj_ptr + c * 4u)));
            uint lag = n0 + j;
            for (uint c = 0u; c < pd; ++c) s = fma(p_reg[c], float(rwb_h[ulong(c) * n_lags + lag]), s);
        }
        if (T <= 2048u) s_sc[j] = s;
        lmax = max(lmax, s);
    }
    float smax = simd_max(lmax);
    if ((tid & 31u) == 0u) s_red[sg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) s_red[0] = max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_red[0];

    float lsum = 0.0f;
    device half *out_row = wts + (ulong(h) * T + i) * T;
    if (T <= 2048u) {
        for (uint j = tid; j < T; j += 128u) {
            float e = exp(s_sc[j] - gmax);
            s_sc[j] = e;
            lsum += e;
        }
    } else {
        for (uint j = tid; j < T; j += 128u) {
            float s;
            if (j < lo_j || j >= hi_j) {
                s = -1000.0f;
            } else {
                device const half *kj_ptr = qkp + ulong(j) * qkp_dim + qdim + h * qd;
                s = 0.0f;
                for (uint c = 0u; c < qd4; ++c) s += dot(q_reg[c], float4(*(device const half4 *)(kj_ptr + c * 4u)));
                uint lag = n0 + j;
                for (uint c = 0u; c < pd; ++c) s = fma(p_reg[c], float(rwb_h[ulong(c) * n_lags + lag]), s);
            }
            float e = exp(s - gmax);
            out_row[j] = half(e);
            lsum += e;
        }
    }
    float ssum = simd_sum(lsum);
    if ((tid & 31u) == 0u) s_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) s_red[0] = 1.0f / (s_red[0] + s_red[1] + s_red[2] + s_red[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_z = s_red[0];
    if (T <= 2048u) {
        for (uint j = tid; j < T; j += 128u) out_row[j] = half(s_sc[j] * inv_z);
    } else {
        for (uint j = tid; j < T; j += 128u) out_row[j] = half(float(out_row[j]) * inv_z);
    }
}

kernel void tasr_zap_attn_wv_gate(
    constant uint *cfg [[buffer(0)]],
    device const half *wts [[buffer(1)]],
    device const half *v_gated [[buffer(2)]],
    device const half *wm [[buffer(3)]],
    device const half *g_out_sig [[buffer(4)]],
    device half *out [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], H = cfg[1], vd = cfg[2];
    uint vdim = H * vd;
    uint m0 = tgpig.y * 32u, n0 = tgpig.x * 32u, h = tgpig.z;
    if (h >= H) return;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint row = tid >> 2, q = tid & 3u;

    simdgroup_matrix<float, 8, 8> mc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float smem[1024];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = sa + 32u * 32u;

    device const half *wh = wts + ulong(h) * T * T;
    for (uint k0 = 0u; k0 < T; k0 += 32u) {
        uint ka = k0 + q * 8u;
        half4 a0 = half4(0.0h), a1 = half4(0.0h);
        if (m0 + row < T) {
            for (uint t = 0u; t < 4u; ++t) {
                if (ka + t < T) a0[t] = wh[ulong(m0 + row) * T + ka + t];
                if (ka + 4u + t < T) a1[t] = wh[ulong(m0 + row) * T + ka + 4u + t];
            }
        }
        uint kb = k0 + row;
        uint nb = n0 + q * 8u;
        half4 b0 = half4(0.0h), b1 = half4(0.0h);
        if (kb < T) {
            for (uint t = 0u; t < 4u; ++t) {
                if (nb + t < vd) b0[t] = v_gated[ulong(kb) * vdim + h * vd + nb + t];
                if (nb + 4u + t < vd) b1[t] = v_gated[ulong(kb) * vdim + h * vd + nb + 4u + t];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4 *)(sa + row * 32u + q * 8u) = a0;
        *(threadgroup half4 *)(sa + row * 32u + q * 8u + 4u) = a1;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u) = b0;
        *(threadgroup half4 *)(sb + row * 32u + q * 8u + 4u) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_matrix<half, 8, 8> ma[2], mb[2];
            simdgroup_load(ma[0], sa + (sgr * 16u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(ma[1], sa + (sgr * 16u + 8u) * 32u + ik * 8u, 32, 0, false);
            simdgroup_load(mb[0], sb + (ik * 8u) * 32u + sgc * 16u, 32, 0, false);
            simdgroup_load(mb[1], sb + (ik * 8u) * 32u + sgc * 16u + 8u, 32, 0, false);
            simdgroup_multiply_accumulate(mc[0], ma[0], mb[0], mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[0], mb[1], mc[1]);
            simdgroup_multiply_accumulate(mc[2], ma[1], mb[0], mc[2]);
            simdgroup_multiply_accumulate(mc[3], ma[1], mb[1], mc[3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(mc[i * 2u + j], smem + (sgr * 16u + i * 8u) * 32u + sgc * 16u + j * 8u, 32, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r_loc = tid >> 2, c_loc = (tid & 3u) * 8u;
    uint r = m0 + r_loc;
    if (r < T) {
        for (uint j = 0u; j < 8u; ++j) {
            uint col = n0 + c_loc + j;
            if (col < vd) {
                ulong dst_off = ulong(r) * vdim + h * vd + col;
                float v = (smem[r_loc * 32u + c_loc + j] + float(wm[dst_off])) * float(g_out_sig[dst_off]);
                out[dst_off] = half(v);
            }
        }
    }
}

kernel void tasr_zap_conv_cumsum(
    constant uint *cfg [[buffer(0)]],
    device const half *xy [[buffer(1)]],
    device const float *wm_w [[buffer(2)]],
    device half *wm_out [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint T = cfg[0], D = cfg[1];
    uint c = gid;
    if (c >= D) return;
    float ww = wm_w[c];
    float cumsum = 0.0f;
    for (uint i = 0u; i < T; ++i) {
        cumsum += float(xy[ulong(i) * (2u * D) + c]);
        wm_out[ulong(i) * D + c] = half(cumsum * (1.0f / float(i + 1u)) * ww);
    }
}

kernel void tasr_zap_conv_dw_silu(
    constant uint *cfg [[buffer(0)]],
    device const half *xy [[buffer(1)]],
    device const half *wm [[buffer(2)]],
    device const float *dw_w [[buffer(3)]],
    device half *out [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], D = cfg[1], K = cfg[2];
    uint c = gid.x, i = gid.y;
    if (c >= D || i >= T) return;
    uint lp = K - 1u;
    uint j0 = (i < lp) ? (lp - i) : 0u;
    float conv_v = 0.0f;
    for (uint j = j0; j < K; ++j) {
        uint ti = i + j - lp;
        conv_v = fma(dw_w[ulong(j) * D + c], float(xy[ulong(ti) * (2u * D) + c]), conv_v);
    }
    float yg = tasr_sigmoid(float(xy[ulong(i) * (2u * D) + D + c]));
    float h = (conv_v + float(wm[ulong(i) * D + c])) * yg;
    out[ulong(i) * D + c] = half(tasr_silu(h));
}

kernel void tasr_zap_bypass_ms(
    constant uint *cfg [[buffer(0)]],
    device half *src [[buffer(1)]],
    device const half *orig [[buffer(2)]],
    device float *row_ms [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], D = cfg[1];
    if (tg >= T) return;
    device half *sr = src + ulong(tg) * D;
    device const half *orr = orig + ulong(tg) * D;
    float lsum = 0.0f;
    for (uint c = tid; c < D; c += 128u) {
        float o = float(orr[c]);
        float v = o + 0.25f * (float(sr[c]) - o);
        sr[c] = half(v);
        lsum = fma(v, v, lsum);
    }
    threadgroup float s_red[4];
    float ssum = simd_sum(lsum);
    if ((tid & 31u) == 0u) s_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        row_ms[tg] = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D);
    }
}

kernel void tasr_zap_seqnorm_mults(
    constant uint *cfg [[buffer(0)]],
    device const float *row_ms [[buffer(1)]],
    device float *row_mult [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    uint T = cfg[0];
    float scale = as_type<float>(cfg[1]);
    float offset = as_type<float>(cfg[2]);
    float bf = as_type<float>(cfg[3]);
    float run = as_type<float>(cfg[4]);
    for (uint t = 0u; t < T; ++t) {
        run += row_ms[t];
        float len = bf + float(t + 1u);
        row_mult[t] = scale * sqrt(len / max(run, 1e-12f)) + offset;
    }
}

kernel void tasr_zap_apply_seqnorm_bypass(
    constant uint *cfg [[buffer(0)]],
    device half *src [[buffer(1)]],
    device const float *row_mult [[buffer(2)]],
    device half *bypass_acc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint T = cfg[0], D = cfg[1];
    float rl = as_type<float>(cfg[2]);
    uint c = gid.x, i = gid.y;
    if (c >= D || i >= T) return;
    ulong off = ulong(i) * D + c;
    float v = clamp(float(src[off]) * row_mult[i], -5.0f, 5.0f);
    src[off] = half(v);
    bypass_acc[off] = half(fma(rl, v, float(bypass_acc[off])));
}

kernel void tasr_zap_rmsnorm_to_f32(
    constant uint *cfg [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint T = cfg[0], D = cfg[1];
    float scale = as_type<float>(cfg[2]);
    float eps2 = as_type<float>(cfg[3]);
    if (tg >= T) return;
    device const half *sr = src + ulong(tg) * D;
    device float *dr = dst + ulong(tg) * D;
    float lsum = 0.0f;
    for (uint c = tid; c < D; c += 128u) {
        float v = float(sr[c]);
        lsum = fma(v, v, lsum);
    }
    threadgroup float s_red[4];
    float ssum = simd_sum(lsum);
    if ((tid & 31u) == 0u) s_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ms = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D);
        s_red[0] = scale * rsqrt(ms + eps2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mult = s_red[0];
    for (uint c = tid; c < D; c += 128u) {
        dr[c] = float(sr[c]) * mult;
    }
}
