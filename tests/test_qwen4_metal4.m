#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
#include "../src/metal/qwen4_q4a_interleave.h"

enum { MAX_ROWS = 16, SLOTS = 9, HC_STRIDE = 268, PF_ROWS = 96, EXPERTS = 256, EXPERT_BYTES = 589824, HC_SPLITS_BF16 = 4, HC_SPLITS_Q8 = 8 };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> spec_lib, prefill_lib, metal4_lib;
static int failures = 0;

typedef struct { __unsafe_unretained id<MTLBuffer> buf; size_t off; } arg_t;
typedef struct { MTLSize grid; NSUInteger threads; } dispatch_t;

static float uniform(void) { return (float)rand() / (float)RAND_MAX; }

static id<MTLBuffer> buffer(size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    memset([b contents], 0, bytes);
    return b;
}

static id<MTLBuffer> random_floats(size_t n, float lo, float hi)
{
    id<MTLBuffer> b = buffer(n * 4);
    float *p = [b contents];
    for (size_t i = 0; i < n; i++) p[i] = lo + (hi - lo) * uniform();
    return b;
}

static void parallel(size_t n, void (^body)(size_t)) { dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), body); }

static id<MTLBuffer> random_matrices(size_t count, size_t n, size_t k)
{
    const size_t stride = q4a_matrix_bytes(n, k);
    id<MTLBuffer> b = buffer(count * stride);
    uint8_t *base = [b contents];
    const unsigned seed = (unsigned)rand();
    parallel(count, ^(size_t m) {
        unsigned state = seed + (unsigned)m * 7919u;
        uint8_t *w = base + m * stride;
        for (size_t i = 0; i < n * k / 2; i++) w[i] = (uint8_t)(rand_r(&state) >> 7);
        __fp16 *dm = (__fp16 *)(w + n * k / 2);
        for (size_t i = 0; i < n * k / 64; i++) {
            const float d = 0.001f + 0.004f * (float)rand_r(&state) / (float)RAND_MAX;
            dm[2 * i] = (__fp16)d;
            dm[2 * i + 1] = (__fp16)(-d * (6.5f + 2.0f * (float)rand_r(&state) / (float)RAND_MAX));
        }
    });
    return b;
}

static id<MTLBuffer> interleaved(id<MTLBuffer> src, size_t count, size_t n, size_t k)
{
    const size_t stride = q4a_matrix_bytes(n, k);
    id<MTLBuffer> b = buffer([src length]);
    memcpy([b contents], [src contents], [src length]);
    uint8_t *w = [b contents];
    parallel(count, ^(size_t m) { q4a_interleave_matrix(w + m * stride, n, k); });
    return b;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, const char *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) { fprintf(stderr, "missing %s: %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return p;
}

static id<MTLComputePipelineState> pipeline_f32(id<MTLLibrary> lib, const char *name)
{
    NSError *err = nil;
    const bool full_precision = true;
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    [values setConstantValue:&full_precision type:MTLDataTypeBool atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:values error:&err];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) { fprintf(stderr, "missing %s: %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return p;
}

static double run_command(id<MTLComputePipelineState> p, const uint32_t *cfg, size_t cfg_bytes, const arg_t *args, int n_args,
                       dispatch_t d, int repeats)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    int base = 0;
    if (cfg) { [e setBytes:cfg length:cfg_bytes atIndex:0]; base = 1; }
    for (int i = 0; i < n_args; i++) [e setBuffer:args[i].buf offset:args[i].off atIndex:base + i];
    for (int r = 0; r < repeats; r++)
        [e dispatchThreadgroups:d.grid threadsPerThreadgroup:MTLSizeMake(d.threads, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "command failed: %s\n", [[cb.error localizedDescription] UTF8String]);
        exit(1);
    }
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / repeats;
}

static double dispatch(id<MTLComputePipelineState> p, const uint32_t *cfg, size_t cfg_bytes, const arg_t *args, int n_args,
                       dispatch_t d, int repeats)
{
    double best = 1e9;
    for (int i = 0; i < (repeats > 1 ? 8 : 1); i++) best = fmin(best, run_command(p, cfg, cfg_bytes, args, n_args, d, repeats));
    return best;
}

typedef struct { double max_err, max_ref, cosine; } diff_t;

static diff_t diff(const float *ref, const float *got, size_t n)
{
    diff_t d = {0};
    double dot = 0, rr = 0, gg = 0;
    for (size_t i = 0; i < n; i++) {
        double a = ref[i], b = got[i], err = fabs(a - b);
        if (!(err <= d.max_err)) d.max_err = err;
        d.max_ref = fmax(d.max_ref, fabs(a));
        dot += a * b; rr += a * a; gg += b * b;
    }
    d.cosine = dot / sqrt(rr * gg);
    return d;
}

static void report(const char *name, const float *exact, const float *msl32, const float *metal4, size_t n, double ms_old, double ms_new)
{
    const diff_t o = diff(exact, msl32, n), m = diff(exact, metal4, n), x = diff(msl32, metal4, n);
    const double fp16_input_rounding = ldexp(1.0, -11) * m.max_ref;
    const int ok = m.max_ref > 0 && m.max_err <= fmax(1.05 * o.max_err, fp16_input_rounding) && m.max_err <= 3e-3 * m.max_ref &&
                   m.cosine > 0.999999 && x.cosine > 0.999995;
    if (!ok) failures++;
    printf("%-26s %s | vs f64: msl32 err=%.2e cos=%.9f, metal4 err=%.2e cos=%.9f | metal4 vs msl32 err=%.2e cos=%.9f | max=%.2f | %.3f -> %.3f ms\n",
           name, ok ? "PASS" : "FAIL", o.max_err, o.cosine, m.max_err, m.cosine, x.max_err, x.cosine, m.max_ref, ms_old, ms_new);
}

static void report_quantized(const char *name, const float *exact, const float *quantized, const float *got, size_t n, double min_cosine)
{
    const diff_t e = diff(exact, got, n), q = diff(quantized, got, n);
    const int ok = q.max_ref > 0 && q.max_err <= 3e-3 * q.max_ref && q.cosine > 0.999999 && e.cosine > min_cosine;
    if (!ok) failures++;
    printf("%-26s %s | vs f64 on the same quantized operands: err=%.2e cos=%.9f | vs f64 unquantized: err=%.2e cos=%.9f | max=%.2f\n",
           name, ok ? "PASS" : "FAIL", q.max_err, q.cosine, e.max_err, e.cosine, e.max_ref);
}

static double silu(double v) { return v / (1.0 + exp(-v)); }

static double q4a_dot(const uint8_t *w, size_t n, size_t k, size_t r, const float *x, const double *scale)
{
    #pragma clang fp reassociate(on)
    const __fp16 *dm = (const __fp16 *)(w + n * k / 2) + r * (k / 64) * 2;
    double acc = 0;
    for (size_t g = 0; g < k / 64; g++) {
        const uint8_t *q = w + (r * k + g * 64) / 2;
        const float *xg = x + g * 64;
        double weighted = 0, plain = 0;
        for (size_t i = 0; i < 32; i++) {
            weighted += (double)(q[i] & 15) * xg[2 * i] + (double)(q[i] >> 4) * xg[2 * i + 1];
            plain += (double)xg[2 * i] + (double)xg[2 * i + 1];
        }
        acc += ((double)dm[2 * g] * weighted + (double)dm[2 * g + 1] * plain) * (scale ? scale[g / 2] : 1.0);
    }
    return acc;
}

static void test_gemm(uint32_t k, uint32_t n, uint32_t nt)
{
    id<MTLBuffer> w = random_matrices(1, n, k), wi = interleaved(w, 1, n, k);
    id<MTLBuffer> x = random_floats((size_t)nt * k, -1, 1), a = buffer((size_t)nt * n * 4), b = buffer((size_t)nt * n * 4), f = buffer((size_t)nt * n * 4);
    const uint32_t cfg[4] = {k, n, nt, n};
    const int prefill = nt > MAX_ROWS;
    dispatch_t od = {prefill ? MTLSizeMake((n + 63) / 64, (nt + 63) / 64, 1) : MTLSizeMake(n / 32, (nt + 7) / 8, 1), 128};
    dispatch_t nd = {MTLSizeMake(n / 32, (nt + 15) / 16, 1), 128};
    double mo = dispatch(pipeline(prefill ? prefill_lib : spec_lib, prefill ? "q4_pf_gemm_q4a" : "q4_mm_q4p_nt4_32r"), cfg, 12, (arg_t[]){{w, 0}, {x, 0}, {a, 0}}, 3, od, 10);
    double mn = dispatch(pipeline(metal4_lib, "m4_gemm"), cfg, 16, (arg_t[]){{wi, 0}, {x, 0}, {b, 0}}, 3, nd, 10);
    float *ref = [f contents];
    parallel(n, ^(size_t r) {
        for (uint32_t t = 0; t < nt; t++) ref[(size_t)t * n + r] = (float)q4a_dot([w contents], n, k, r, (const float *)[x contents] + (size_t)t * k, NULL);
    });
    char name[64];
    snprintf(name, sizeof name, "gemm %ux%u nt=%u", n, k, nt);
    report(name, ref, [a contents], [b contents], (size_t)nt * n, mo, mn);
}

static void test_ssm_out(uint32_t nt)
{
    const uint32_t k = 4096, n = 2048, cfg[3] = {k, n, nt};
    id<MTLBuffer> w = random_matrices(1, n, k), wi = interleaved(w, 1, n, k);
    id<MTLBuffer> raw = random_floats((size_t)MAX_ROWS * k, -3, 3), rms = random_floats((size_t)MAX_ROWS * 512, 1, 90);
    id<MTLBuffer> parts = buffer((size_t)8 * MAX_ROWS * n * 4), a = buffer((size_t)MAX_ROWS * n * 4), b = buffer((size_t)MAX_ROWS * n * 4), f = buffer((size_t)MAX_ROWS * n * 4);
    double mo = dispatch(pipeline(spec_lib, "q4_mm_q4p_ssm_out_sk4_nt"), cfg, 12, (arg_t[]){{w, 0}, {raw, 0}, {rms, 0}, {parts, 0}}, 4, (dispatch_t){MTLSizeMake(64, 8, (nt + 7) / 8), 128}, 10);
    double mn = dispatch(pipeline(metal4_lib, "m4_ssm_out"), cfg, 12, (arg_t[]){{wi, 0}, {raw, 0}, {rms, 0}, {b, 0}}, 4, (dispatch_t){MTLSizeMake(64, 1, 1), 128}, 10);
    const float *p = [parts contents], *g = [rms contents];
    float *sum = [a contents], *ref = [f contents];
    for (size_t s = 0; s < 8; s++)
        for (size_t i = 0; i < (size_t)nt * n; i++) sum[i] += p[s * MAX_ROWS * n + i];
    parallel(nt, ^(size_t t) {
        double inv[32];
        for (int h = 0; h < 32; h++) {
            double s = 0;
            for (int i = 0; i < 16; i++) s += g[(t * 32 + h) * 16 + i];
            inv[h] = 1.0 / sqrt(s / 128.0 + 1e-6);
        }
        for (size_t r = 0; r < n; r++) ref[t * n + r] = (float)q4a_dot([w contents], n, k, r, (const float *)[raw contents] + t * k, inv);
    });
    char name[64];
    snprintf(name, sizeof name, "ssm_out nt=%u", nt);
    report(name, ref, sum, [b contents], (size_t)nt * n, mo, mn);
}

static void test_swiglu(uint32_t nt)
{
    const uint32_t k = 2048, n = 6144, cfg[5] = {k, n, nt, n, 0};
    id<MTLBuffer> g = random_matrices(1, n, k), u = random_matrices(1, n, k), gi = interleaved(g, 1, n, k), ui = interleaved(u, 1, n, k);
    id<MTLBuffer> x = random_floats((size_t)nt * k, -3, 3), a = buffer((size_t)nt * n * 4), b = buffer((size_t)nt * n * 4), f = buffer((size_t)nt * n * 4);
    dispatch_t d = {MTLSizeMake(n / 32, 1, 1), 128};
    double mo = dispatch(pipeline(spec_lib, "q4_mm_q4p_swiglu_nt"), cfg, 12, (arg_t[]){{g, 0}, {u, 0}, {x, 0}, {a, 0}}, 4, d, 10);
    double mn = dispatch(pipeline(metal4_lib, "m4_swiglu"), cfg, 20, (arg_t[]){{gi, 0}, {ui, 0}, {x, 0}, {b, 0}}, 4, d, 10);
    float *ref = [f contents];
    parallel(n, ^(size_t r) {
        for (uint32_t t = 0; t < nt; t++) {
            const float *xt = (const float *)[x contents] + (size_t)t * k;
            ref[(size_t)t * n + r] = (float)(silu(q4a_dot([g contents], n, k, r, xt, NULL)) * q4a_dot([u contents], n, k, r, xt, NULL));
        }
    });
    char name[64];
    snprintf(name, sizeof name, "draft swiglu nt=%u", nt);
    report(name, ref, [a contents], [b contents], (size_t)nt * n, mo, mn);
}

static id<MTLBuffer> random_bf16(size_t n)
{
    id<MTLBuffer> b = buffer(n * 2);
    uint16_t *p = [b contents];
    for (size_t i = 0; i < n; i++) {
        float f = 0.04f * (uniform() - 0.5f);
        uint32_t bits;
        memcpy(&bits, &f, 4);
        p[i] = (uint16_t)(bits >> 16);
    }
    return b;
}

static id<MTLBuffer> interleaved_bf16(id<MTLBuffer> src, size_t n, size_t k)
{
    id<MTLBuffer> b = buffer(n * k * 2);
    memcpy([b contents], [src contents], n * k * 2);
    uint8_t *tmp = malloc(Q4A_ILV_ROWS * k * 2);
    bf16_interleave_matrix([b contents], n, k, tmp);
    free(tmp);
    return b;
}

static void test_hyper_connection(uint32_t n_rows, uint32_t nt)
{
    const uint32_t k = 8192, prefill = nt > MAX_ROWS, stride = prefill ? nt : MAX_ROWS;
    id<MTLBuffer> wd = random_bf16((size_t)n_rows * k), wu = random_bf16((size_t)k * 256);
    id<MTLBuffer> wdi = interleaved_bf16(wd, n_rows, k), wui = interleaved_bf16(wu, k, 256), x = random_floats((size_t)nt * k, -2, 2);
    id<MTLBuffer> part_a = buffer((size_t)8 * MAX_ROWS * HC_STRIDE * 4), part_b = buffer((size_t)4 * stride * HC_STRIDE * 4), lo = buffer((size_t)nt * 256 * 4);
    id<MTLBuffer> down_a = buffer((size_t)nt * HC_STRIDE * 4), down_b = buffer((size_t)nt * HC_STRIDE * 4), f = buffer((size_t)nt * 2048 * 4);
    id<MTLBuffer> cur_a = buffer((size_t)nt * 2048 * 4), cur_b = buffer((size_t)nt * 2048 * 4);
    double mo, mn;
    if (prefill) {
        const uint32_t dcfg[2] = {n_rows, nt};
        mo = dispatch(pipeline_f32(prefill_lib, "q4_pf_hc_down_bf16"), dcfg, 8, (arg_t[]){{wd, 0}, {x, 0}, {down_a, 0}, {lo, 0}}, 4, (dispatch_t){MTLSizeMake((n_rows + 63) / 64, (nt + 31) / 32, 1), 128}, 10);
        mo += dispatch(pipeline_f32(prefill_lib, "q4_pf_hc_up_pre_bf16"), &nt, 4, (arg_t[]){{wu, 0}, {lo, 0}, {x, 0}, {cur_a, 0}}, 4, (dispatch_t){MTLSizeMake(32, (nt + 31) / 32, 1), 128}, 10);
    } else {
        const uint32_t dcfg[3] = {n_rows, k, nt}, ucfg[3] = {n_rows, nt, 8};
        mo = dispatch(pipeline(spec_lib, "q4_mm_bf16_hc_down_s8_nt"), dcfg, 12, (arg_t[]){{wd, 0}, {x, 0}, {part_a, 0}}, 3, (dispatch_t){MTLSizeMake((n_rows + 7) / 8, 8, (nt + 7) / 8), 128}, 10);
        mo += dispatch(pipeline(spec_lib, "q4_mm_bf16_hc_up_pre_nt"), ucfg, 12, (arg_t[]){{x, 0}, {part_a, 0}, {wu, 0}, {down_a, 0}, {cur_a, 0}}, 5, (dispatch_t){MTLSizeMake(256, (nt + 7) / 8, 1), 128}, 10);
    }
    const uint32_t cfg[3] = {n_rows, nt, stride};
    mn = dispatch(pipeline(metal4_lib, "m4_hc_down"), cfg, 12, (arg_t[]){{wdi, 0}, {x, 0}, {part_b, 0}}, 3, (dispatch_t){MTLSizeMake((n_rows + 31) / 32, (nt + 15) / 16, 4), 128}, 10);
    mn += dispatch(pipeline(metal4_lib, "m4_hc_up_mix"), cfg, 12, (arg_t[]){{wui, 0}, {part_b, 0}, {x, 0}, {down_b, 0}, {cur_b, 0}}, 5, (dispatch_t){MTLSizeMake(64, (nt + 15) / 16, 1), 128}, 10);

    const uint16_t *d = [wd contents], *u = [wu contents];
    const float *xs = [x contents];
    float *ref = [f contents];
    float *inject = calloc((size_t)nt * 4, 4), *ia = calloc((size_t)nt * 4, 4), *ib = calloc((size_t)nt * 4, 4);
    parallel(nt, ^(size_t t) {
        double h[260];
        for (uint32_t r = 0; r < n_rows; r++) {
            double s = 0;
            for (uint32_t i = 0; i < k; i++) s += (double)bf16_bits_to_float(d[(size_t)r * k + i]) * xs[t * k + i];
            h[r] = 0.25 * s;
            if (r < 256) h[r] = silu(h[r]);
            else inject[t * 4 + r - 256] = (float)h[r];
        }
        for (uint32_t c = 0; c < 2048; c++) {
            double out = 0;
            for (uint32_t st = 0; st < 4; st++) {
                double g = 0;
                for (uint32_t i = 0; i < 256; i++) g += (double)bf16_bits_to_float(u[((size_t)st * 2048 + c) * 256 + i]) * h[i];
                out += xs[t * k + st * 2048 + c] / (1.0 + exp(-g));
            }
            ref[t * 2048 + c] = (float)(0.25 * out);
        }
    });
    char name[64];
    snprintf(name, sizeof name, "hc rows=%u nt=%u", n_rows, nt);
    report(name, ref, [cur_a contents], [cur_b contents], (size_t)nt * 2048, mo, mn);
    if (n_rows > 256) {
        for (size_t t = 0; t < nt; t++)
            for (size_t c = 0; c < 4; c++) {
                ia[t * 4 + c] = ((const float *)[down_a contents])[t * HC_STRIDE + 256 + c];
                ib[t * 4 + c] = ((const float *)[down_b contents])[t * HC_STRIDE + 256 + c];
            }
        snprintf(name, sizeof name, "hc inject nt=%u", nt);
        report(name, inject, ia, ib, (size_t)nt * 4, mo, mn);
    }
    free(inject); free(ia); free(ib);
}

static float gaussian(void)
{
    const float u = 1.0f - uniform() * 0.999999f, v = uniform();
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static id<MTLBuffer> gaussian_bf16(size_t n, float sigma)
{
    id<MTLBuffer> b = buffer(n * 2);
    uint16_t *p = [b contents];
    for (size_t i = 0; i < n; i++) {
        const float f = sigma * gaussian();
        uint32_t bits;
        memcpy(&bits, &f, 4);
        p[i] = (uint16_t)((bits + 0x8000u) >> 16);
    }
    return b;
}

static id<MTLBuffer> activations(size_t n)
{
    id<MTLBuffer> b = buffer(n * 4);
    float *p = [b contents];
    for (size_t i = 0; i < n; i++) p[i] = gaussian() * (rand() % 256 == 0 ? 8.0f : 1.0f);
    return b;
}

static id<MTLBuffer> hc_q8(id<MTLBuffer> src, size_t n, size_t k)
{
    id<MTLBuffer> b = buffer(hc_q8_matrix_bytes(n, k));
    const uint16_t *w = [src contents];
    uint8_t *dst = [b contents];
    parallel((n + Q4A_ILV_ROWS - 1) / Q4A_ILV_ROWS, ^(size_t i) { hc_q8_quantize_rows(w, dst, n, k, i * Q4A_ILV_ROWS); });
    return b;
}

static float *bf16_floats(id<MTLBuffer> src, size_t n)
{
    float *f = malloc(n * 4);
    for (size_t i = 0; i < n; i++) f[i] = bf16_bits_to_float(((const uint16_t *)[src contents])[i]);
    return f;
}

static float *hc_q8_floats(id<MTLBuffer> q8, size_t n, size_t k)
{
    float *f = malloc(n * k * 4);
    const int8_t *codes = [q8 contents];
    const __fp16 *steps = (const __fp16 *)(codes + n * k);
    for (size_t r = 0; r < n; r++) {
        const size_t row0 = r / 32 * 32, rows = n - row0 < 32 ? n - row0 : 32;
        for (size_t i = 0; i < k; i++) {
            const size_t cell = i / 16, code = row0 * k + (cell * rows + r - row0) * 16 + i % 16;
            f[r * k + i] = (float)((double)codes[code] * (double)steps[row0 * (k / 32) + (i / 32) * rows + r - row0] / HC_Q8_GAIN);
        }
    }
    return f;
}

static void hc_reference(const float *down, const float *up, const float *xs, uint32_t n_rows, uint32_t nt, float *cur, float *inject)
{
    parallel(nt, ^(size_t t) {
        double h[260];
        const float *x = xs + t * 8192;
        for (uint32_t r = 0; r < n_rows; r++) {
            double s = 0;
            for (uint32_t i = 0; i < 8192; i++) s += (double)down[(size_t)r * 8192 + i] * x[i];
            h[r] = r < 256 ? silu(0.25 * s) : 0.25 * s;
        }
        for (uint32_t r = 256; r < n_rows; r++) inject[t * 4 + r - 256] = (float)h[r];
        for (uint32_t c = 0; c < 2048; c++) {
            double out = 0;
            for (uint32_t st = 0; st < 4; st++) {
                double g = 0;
                for (uint32_t i = 0; i < 256; i++) g += (double)up[((size_t)st * 2048 + c) * 256 + i] * h[i];
                out += x[st * 2048 + c] / (1.0 + exp(-g));
            }
            cur[t * 2048 + c] = (float)(0.25 * out);
        }
    });
}

static void test_hyper_connection_q8(uint32_t n_rows, uint32_t nt)
{
    const uint32_t stride = nt > MAX_ROWS ? nt : MAX_ROWS, cfg[3] = {n_rows, nt, stride};
    id<MTLBuffer> wd = gaussian_bf16((size_t)n_rows * 8192, 0.012f), wu = gaussian_bf16((size_t)8192 * 256, 0.05f);
    id<MTLBuffer> qd = hc_q8(wd, n_rows, 8192), qu = hc_q8(wu, 8192, 256), x = activations((size_t)nt * 8192);
    id<MTLBuffer> part = buffer((size_t)HC_SPLITS_Q8 * stride * HC_STRIDE * 4), down = buffer((size_t)nt * HC_STRIDE * 4), cur = buffer((size_t)nt * 2048 * 4);
    dispatch(pipeline(metal4_lib, "m4_hc_down_q8"), cfg, 12, (arg_t[]){{qd, 0}, {x, 0}, {part, 0}}, 3, (dispatch_t){MTLSizeMake((n_rows + 31) / 32, (nt + 15) / 16, HC_SPLITS_Q8), 128}, 1);
    dispatch(pipeline(metal4_lib, "m4_hc_up_mix_q8"), cfg, 12, (arg_t[]){{qu, 0}, {part, 0}, {x, 0}, {down, 0}, {cur, 0}}, 5, (dispatch_t){MTLSizeMake(64, (nt + 15) / 16, 1), 128}, 1);
    float *fd = bf16_floats(wd, (size_t)n_rows * 8192), *fu = bf16_floats(wu, (size_t)8192 * 256);
    float *gd = hc_q8_floats(qd, n_rows, 8192), *gu = hc_q8_floats(qu, 8192, 256);
    float *ref = malloc((size_t)nt * 2048 * 4), *qref = malloc((size_t)nt * 2048 * 4);
    float *inj = calloc((size_t)nt * 4, 4), *qinj = calloc((size_t)nt * 4, 4), *got = calloc((size_t)nt * 4, 4);
    hc_reference(fd, fu, [x contents], n_rows, nt, ref, inj);
    hc_reference(gd, gu, [x contents], n_rows, nt, qref, qinj);
    char name[64];
    snprintf(name, sizeof name, "hc q8 rows=%u nt=%u", n_rows, nt);
    report_quantized(name, ref, qref, [cur contents], (size_t)nt * 2048, 0.99995);
    if (n_rows > 256) {
        for (size_t t = 0; t < nt; t++) memcpy(got + t * 4, (const float *)[down contents] + t * HC_STRIDE + 256, 16);
        snprintf(name, sizeof name, "hc q8 inject nt=%u", nt);
        report_quantized(name, inj, qinj, got, (size_t)nt * 4, 0.9995);
    }
    free(fd); free(fu); free(gd); free(gu); free(ref); free(qref); free(inj); free(qinj); free(got);
}

typedef struct { id<MTLBuffer> codes, scales; float *floats; } i8_rows_t;

static double encode_i8(id<MTLBuffer> x, i8_rows_t r, size_t n, int repeats)
{
    const uint32_t groups = (uint32_t)(n / 64);
    return dispatch(pipeline(metal4_lib, "m4_i8_quantize"), &groups, 4, (arg_t[]){{x, 0}, {r.codes, 0}, {r.scales, 0}}, 3,
                    (dispatch_t){MTLSizeMake((groups + 127) / 128, 1, 1), 128}, repeats);
}

static i8_rows_t quantize_i8(id<MTLBuffer> x, size_t n)
{
    i8_rows_t r = {buffer(n), buffer(n / 8), malloc(n * 4)};
    encode_i8(x, r, n, 1);
    const float *in = [x contents];
    size_t mismatched = 0;
    for (size_t g = 0; g < n / 64; g++) {
        float peak = 0;
        for (size_t i = 0; i < 64; i++) peak = fmaxf(peak, fabsf(in[g * 64 + i]));
        for (size_t i = 0; i < 64; i++) {
            const double q = peak > 0 ? rint((double)in[g * 64 + i] * 127.0 / peak) : 0;
            mismatched += abs((int)q - ((const int8_t *)[r.codes contents])[g * 64 + i]) > 1;
            r.floats[g * 64 + i] = (float)(((const int8_t *)[r.codes contents])[g * 64 + i] * (double)peak / 127.0);
        }
    }
    if (mismatched) { failures++; printf("i8 quantize FAIL: %zu codes differ from the reference\n", mismatched); }
    return r;
}

static void q4a_reference(id<MTLBuffer> w, size_t off, uint32_t n, uint32_t k, const float *x, uint32_t nt, float *out)
{
    const uint8_t *m = (const uint8_t *)[w contents] + off;
    parallel(n, ^(size_t r) {
        for (uint32_t t = 0; t < nt; t++) out[(size_t)t * n + r] = (float)q4a_dot(m, n, k, r, x + (size_t)t * k, NULL);
    });
}

static void test_i8_gemm(uint32_t k, uint32_t n, uint32_t nt)
{
    id<MTLBuffer> w = random_matrices(1, n, k), wi = interleaved(w, 1, n, k), x = activations((size_t)nt * k), y = buffer((size_t)nt * n * 4);
    i8_rows_t r = quantize_i8(x, (size_t)nt * k);
    const uint32_t cfg[3] = {k, n, nt};
    dispatch(pipeline(metal4_lib, "m4_i8_gemm"), cfg, 12, (arg_t[]){{wi, 0}, {r.codes, 0}, {r.scales, 0}, {y, 0}}, 4,
             (dispatch_t){MTLSizeMake((n + 127) / 128, (nt + 31) / 32, 1), 128}, 1);
    float *ref = malloc((size_t)nt * n * 4), *qref = malloc((size_t)nt * n * 4);
    q4a_reference(w, 0, n, k, [x contents], nt, ref);
    q4a_reference(w, 0, n, k, r.floats, nt, qref);
    char name[64];
    snprintf(name, sizeof name, "i8 gemm %ux%u nt=%u", n, k, nt);
    report_quantized(name, ref, qref, [y contents], (size_t)nt * n, 0.9995);
    free(ref); free(qref); free(r.floats);
}

typedef struct { id<MTLBuffer> gate, up, down, sgate, sup, sdown; } moe_weights_t;

static moe_weights_t moe_random(void)
{
    return (moe_weights_t){random_matrices(EXPERTS, 512, 2048), random_matrices(EXPERTS, 512, 2048), random_matrices(EXPERTS, 2048, 512),
                           random_matrices(1, 512, 2048), random_matrices(1, 512, 2048), random_matrices(1, 2048, 512)};
}

static moe_weights_t moe_interleaved(moe_weights_t w)
{
    return (moe_weights_t){interleaved(w.gate, EXPERTS, 512, 2048), interleaved(w.up, EXPERTS, 512, 2048), interleaved(w.down, EXPERTS, 2048, 512),
                           interleaved(w.sgate, 1, 512, 2048), interleaved(w.sup, 1, 512, 2048), interleaved(w.sdown, 1, 2048, 512)};
}

static void cpu_moe(moe_weights_t w, uint32_t nt, const int32_t *ids, const float *cur, const float *act_in, const float *top_w, float *act, float *out)
{
    parallel((size_t)nt * SLOTS, ^(size_t i) {
        const size_t t = i / SLOTS, s = i % SLOTS;
        const size_t off = s < 8 ? (size_t)ids[t * 8 + s] * EXPERT_BYTES : 0;
        const uint8_t *g = (const uint8_t *)[(s < 8 ? w.gate : w.sgate) contents] + off, *u = (const uint8_t *)[(s < 8 ? w.up : w.sup) contents] + off;
        const uint8_t *d = (const uint8_t *)[(s < 8 ? w.down : w.sdown) contents] + off;
        for (size_t r = 0; r < 512; r++)
            act[i * 512 + r] = (float)(silu(q4a_dot(g, 512, 2048, r, cur + t * 2048, NULL)) * q4a_dot(u, 512, 2048, r, cur + t * 2048, NULL));
        for (size_t r = 0; r < 2048; r++) out[i * 2048 + r] = (float)(q4a_dot(d, 2048, 512, r, act_in + i * 512, NULL) * top_w[i]);
    });
}

static void pick_experts(uint32_t pool, int32_t *ids)
{
    for (int s = 0; s < 8; s++) {
        int dup;
        do {
            ids[s] = (int32_t)((uint32_t)rand() % pool * (EXPERTS / pool));
            dup = 0;
            for (int j = 0; j < s; j++) dup |= ids[j] == ids[s];
        } while (dup);
    }
}

typedef struct { id<MTLBuffer> cur, top_w, act[2], out[2]; int32_t *ids; double ms[2][2]; } moe_run_t;

static moe_run_t moe_begin(uint32_t nt, uint32_t pool)
{
    const size_t act_n = (size_t)nt * SLOTS * 512, out_n = (size_t)nt * SLOTS * 2048;
    moe_run_t m = {random_floats((size_t)nt * 2048, -3, 3), random_floats((size_t)nt * SLOTS, 0.05f, 0.4f),
                   {buffer(act_n * 4), buffer(act_n * 4)}, {buffer(out_n * 4), buffer(out_n * 4)}, malloc((size_t)nt * 8 * sizeof(int32_t)), {{0}}};
    for (uint32_t t = 0; t < nt; t++) pick_experts(pool, m.ids + t * 8);
    return m;
}

static void moe_end(moe_run_t m, moe_weights_t w, uint32_t nt, const char *kind, uint32_t experts)
{
    const size_t act_n = (size_t)nt * SLOTS * 512, out_n = (size_t)nt * SLOTS * 2048;
    float *act = malloc(act_n * 4), *out = malloc(out_n * 4);
    cpu_moe(w, nt, m.ids, [m.cur contents], [m.act[0] contents], [m.top_w contents], act, out);
    char name[64];
    snprintf(name, sizeof name, "%s gate/up nt=%u e=%u", kind, nt, experts);
    report(name, act, [m.act[0] contents], [m.act[1] contents], act_n, m.ms[0][0], m.ms[0][1]);
    snprintf(name, sizeof name, "%s down nt=%u e=%u", kind, nt, experts);
    report(name, out, [m.out[0] contents], [m.out[1] contents], out_n, m.ms[1][0], m.ms[1][1]);
    free(act); free(out); free(m.ids);
}

static void test_moe_decode(moe_weights_t w, moe_weights_t wi, uint32_t nt)
{
    moe_run_t m = moe_begin(nt, 64);
    id<MTLBuffer> n_uniq = buffer(16), u_exp = buffer(4096), u_mask = buffer(4096), u_slot = buffer(1024 * MAX_ROWS * 4);
    uint32_t *mask = [u_mask contents], *slot = [u_slot contents], count = 0;
    int32_t *expert = [u_exp contents], index[EXPERTS];
    memset(index, 0xff, sizeof index);
    for (uint32_t t = 0; t < nt; t++)
        for (uint32_t s = 0; s < 8; s++) {
            const int32_t e = m.ids[t * 8 + s];
            if (index[e] < 0) { index[e] = (int32_t)count; expert[count++] = e; }
            mask[index[e]] |= 1u << t;
            slot[index[e] * MAX_ROWS + t] = s;
        }
    expert[count] = -1;
    mask[count] = (1u << nt) - 1u;
    for (uint32_t t = 0; t < nt; t++) slot[count * MAX_ROWS + t] = 8;
    *(uint32_t *)[n_uniq contents] = ++count;
    for (int v = 0; v < 2; v++) {
        const moe_weights_t ww = v ? wi : w;
        id<MTLLibrary> lib = v ? metal4_lib : spec_lib;
        m.ms[0][v] = dispatch(pipeline(lib, v ? "m4_moe_gate_up" : "q4_moe_gate_up_dedup_q4"), NULL, 0,
            (arg_t[]){{ww.gate, 0}, {ww.up, 0}, {ww.sgate, 0}, {ww.sup, 0}, {m.cur, 0}, {n_uniq, 0}, {u_exp, 0}, {u_mask, 0}, {u_slot, 0}, {m.act[v], 0}}, 10, (dispatch_t){MTLSizeMake(16, count, 1), 128}, 10);
        m.ms[1][v] = dispatch(pipeline(lib, v ? "m4_moe_down" : "q4_moe_down_dedup_par_q4"), NULL, 0,
            (arg_t[]){{ww.down, 0}, {ww.sdown, 0}, {m.act[0], 0}, {n_uniq, 0}, {u_exp, 0}, {u_mask, 0}, {u_slot, 0}, {m.top_w, 0}, {m.out[v], 0}}, 9, (dispatch_t){MTLSizeMake(32, count, 1), 128}, 10);
    }
    moe_end(m, w, nt, "moe", count);
}

static uint32_t fill_work_tiles(const int32_t *ids, uint32_t nt, uint32_t *tok, uint32_t *slot, uint32_t *tiles)
{
    uint32_t n_tiles = 0, off = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        const uint32_t start = off;
        for (uint32_t i = 0; i < nt * 8; i++)
            if (ids[i] == (int32_t)e) { tok[off] = i / 8; slot[off++] = i % 8; }
        for (uint32_t b = start; b < off; b += 64, n_tiles++) {
            tiles[n_tiles * 4] = e;
            tiles[n_tiles * 4 + 1] = b;
            tiles[n_tiles * 4 + 2] = off - b < 64 ? off - b : 64;
        }
    }
    return n_tiles;
}

static void test_moe_prefill(moe_weights_t w, moe_weights_t wi, uint32_t nt)
{
    moe_run_t m = moe_begin(nt, 64);
    id<MTLBuffer> tok = buffer(nt * 32), slot = buffer(nt * 32), tiles = buffer((EXPERTS + nt) * 16);
    const uint32_t n_tiles = fill_work_tiles(m.ids, nt, [tok contents], [slot contents], [tiles contents]);
    const uint32_t shexp_cfg[5] = {2048, 512, nt, 9 * 512, 8 * 512};
    for (int v = 0; v < 2; v++) {
        const moe_weights_t ww = v ? wi : w;
        id<MTLLibrary> lib = v ? metal4_lib : prefill_lib;
        m.ms[0][v] = dispatch(pipeline(lib, v ? "m4_pf_moe_gate_up" : "q4_pf_moe_gu_q4a"), NULL, 0,
            (arg_t[]){{ww.gate, 0}, {ww.up, 0}, {m.cur, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {m.act[v], 0}}, 7, (dispatch_t){MTLSizeMake(16, n_tiles, 1), 128}, 10);
        m.ms[0][v] += dispatch(pipeline(lib, v ? "m4_swiglu" : "q4_pf_shexp_gu_q4a"), v ? shexp_cfg : &nt, v ? 20 : 4,
            (arg_t[]){{ww.sgate, 0}, {ww.sup, 0}, {m.cur, 0}, {m.act[v], 0}}, 4, (dispatch_t){MTLSizeMake(16, v ? (nt + 15) / 16 : (nt + 63) / 64, 1), 128}, 10);
        m.ms[1][v] = dispatch(pipeline(lib, v ? "m4_pf_moe_down" : "q4_pf_moe_dn_q4a"), NULL, 0,
            (arg_t[]){{ww.down, 0}, {m.act[0], 0}, {m.top_w, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {m.out[v], 0}}, 7, (dispatch_t){MTLSizeMake(32, n_tiles, 1), v ? 64 : 128}, 10);
        m.ms[1][v] += dispatch(pipeline(lib, v ? "m4_pf_shexp_down" : "q4_pf_shexp_dn_q4a"), &nt, 4,
            (arg_t[]){{ww.sdown, 0}, {m.act[0], 0}, {m.top_w, 0}, {m.out[v], 0}}, 4, (dispatch_t){MTLSizeMake(32, v ? (nt + 15) / 16 : (nt + 31) / 32, 1), v ? 64 : 128}, 10);
    }
    moe_end(m, w, nt, "pf moe", n_tiles);
}

static void test_i8_moe(moe_weights_t w, moe_weights_t wi, uint32_t nt)
{
    moe_run_t m = moe_begin(nt, 64);
    m.cur = activations((size_t)nt * 2048);
    const size_t act_n = (size_t)nt * SLOTS * 512, out_n = (size_t)nt * SLOTS * 2048;
    id<MTLBuffer> tok = buffer(nt * 32), slot = buffer(nt * 32), tiles = buffer((EXPERTS + nt) * 16);
    const uint32_t n_tiles = fill_work_tiles(m.ids, nt, [tok contents], [slot contents], [tiles contents]);
    i8_rows_t cur = quantize_i8(m.cur, (size_t)nt * 2048);
    const uint32_t shexp_cfg[5] = {2048, 512, nt, 9 * 512, 8 * 512};
    dispatch(pipeline(metal4_lib, "m4_i8_moe_gate_up"), NULL, 0,
        (arg_t[]){{wi.gate, 0}, {wi.up, 0}, {cur.codes, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {m.act[0], 0}, {cur.scales, 0}}, 8, (dispatch_t){MTLSizeMake(16, n_tiles, 1), 128}, 1);
    dispatch(pipeline(metal4_lib, "m4_i8_swiglu"), shexp_cfg, 20,
        (arg_t[]){{wi.sgate, 0}, {wi.sup, 0}, {cur.codes, 0}, {cur.scales, 0}, {m.act[0], 0}}, 5, (dispatch_t){MTLSizeMake(4, (nt + 31) / 32, 1), 128}, 1);
    i8_rows_t act = quantize_i8(m.act[0], act_n);
    dispatch(pipeline(metal4_lib, "m4_i8_moe_down"), NULL, 0,
        (arg_t[]){{wi.down, 0}, {act.codes, 0}, {m.top_w, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {m.out[0], 0}, {act.scales, 0}}, 8, (dispatch_t){MTLSizeMake(32, n_tiles, 1), 64}, 1);
    dispatch(pipeline(metal4_lib, "m4_i8_shexp_down"), &nt, 4,
        (arg_t[]){{wi.sdown, 0}, {act.codes, 0}, {m.top_w, 0}, {m.out[0], 0}, {act.scales, 0}}, 5, (dispatch_t){MTLSizeMake(32, (nt + 31) / 32, 1), 64}, 1);
    float *a = malloc(act_n * 4), *o = malloc(out_n * 4), *qa = malloc(act_n * 4), *qo = malloc(out_n * 4);
    cpu_moe(w, nt, m.ids, [m.cur contents], [m.act[0] contents], [m.top_w contents], a, o);
    cpu_moe(w, nt, m.ids, cur.floats, act.floats, [m.top_w contents], qa, qo);
    char name[64];
    snprintf(name, sizeof name, "i8 moe gate/up nt=%u", nt);
    report_quantized(name, a, qa, [m.act[0] contents], act_n, 0.999);
    snprintf(name, sizeof name, "i8 moe down nt=%u", nt);
    report_quantized(name, o, qo, [m.out[0] contents], out_n, 0.9995);
    free(a); free(o); free(qa); free(qo); free(cur.floats); free(act.floats); free(m.ids);
}

typedef void (^encode_t)(id<MTLComputeCommandEncoder>);

static double gpu_ms(encode_t body)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    body(e);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "benchmark failed\n"); exit(1); }
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}

static int by_value(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

typedef struct { double best, median; } timing_t;

static void compare(const encode_t *arms, int n_arms, int rounds, timing_t *out)
{
    enum { MAX_ARMS = 4, MAX_ROUNDS = 64 };
    double ms[MAX_ARMS][MAX_ROUNDS];
    for (int a = 0; a < n_arms; a++) gpu_ms(arms[a]);
    for (int r = 0; r < rounds; r++)
        for (int a = 0; a < n_arms; a++) {
            const int arm = (a + r) % n_arms;
            ms[arm][r] = gpu_ms(arms[arm]);
        }
    for (int a = 0; a < n_arms; a++) {
        qsort(ms[a], (size_t)rounds, sizeof(double), by_value);
        out[a] = (timing_t){ms[a][0], ms[a][rounds / 2]};
    }
}

static void encode(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, const uint32_t *cfg, size_t cfg_bytes,
                   const arg_t *args, int n_args, dispatch_t d)
{
    [e setComputePipelineState:p];
    if (cfg) [e setBytes:cfg length:cfg_bytes atIndex:0];
    for (int i = 0; i < n_args; i++) [e setBuffer:args[i].buf offset:args[i].off atIndex:(cfg ? 1 : 0) + i];
    [e dispatchThreadgroups:d.grid threadsPerThreadgroup:MTLSizeMake(d.threads, 1, 1)];
}

static id<MTLBuffer> copies(id<MTLBuffer> src, size_t count)
{
    id<MTLBuffer> b = [dev newBufferWithLength:[src length] * count options:MTLResourceStorageModeShared];
    uint8_t *dst = [b contents];
    parallel(count, ^(size_t i) { memcpy(dst + i * [src length], [src contents], [src length]); });
    return b;
}

static void bench_hc(uint32_t nt)
{
    enum { LAYERS = 40, K = 8192, ROWS = 260 };
    id<MTLBuffer> wd = gaussian_bf16((size_t)ROWS * K, 0.012f), wu = gaussian_bf16((size_t)K * 256, 0.05f);
    id<MTLBuffer> bd = interleaved_bf16(wd, ROWS, K), bu = interleaved_bf16(wu, K, 256), qd = hc_q8(wd, ROWS, K), qu = hc_q8(wu, K, 256);
    id<MTLBuffer> x = activations((size_t)nt * K), part = buffer((size_t)HC_SPLITS_Q8 * MAX_ROWS * HC_STRIDE * 4), down = buffer((size_t)nt * HC_STRIDE * 4), cur = buffer((size_t)nt * 2048 * 4);
    const uint32_t cfg[3] = {ROWS, nt, MAX_ROWS}, *c = cfg;
    double bytes[2];
    encode_t arms[2];
    timing_t t[2];
    for (int q8 = 0; q8 < 2; q8++) {
        id<MTLBuffer> d = q8 ? qd : bd, u = q8 ? qu : bu, ds = copies(d, LAYERS), us = copies(u, LAYERS);
        id<MTLComputePipelineState> pd = pipeline(metal4_lib, q8 ? "m4_hc_down_q8" : "m4_hc_down"), pu = pipeline(metal4_lib, q8 ? "m4_hc_up_mix_q8" : "m4_hc_up_mix");
        const NSUInteger splits = q8 ? HC_SPLITS_Q8 : HC_SPLITS_BF16;
        bytes[q8] = LAYERS * (double)([d length] + [u length]);
        arms[q8] = ^(id<MTLComputeCommandEncoder> e) {
            for (size_t l = 0; l < LAYERS; l++) {
                encode(e, pd, c, 12, (arg_t[]){{ds, l * [d length]}, {x, 0}, {part, 0}}, 3, (dispatch_t){MTLSizeMake((ROWS + 31) / 32, 1, splits), 128});
                encode(e, pu, c, 12, (arg_t[]){{us, l * [u length]}, {part, 0}, {x, 0}, {down, 0}, {cur, 0}}, 5, (dispatch_t){MTLSizeMake(64, 1, 1), 128});
            }
        };
    }
    compare(arms, 2, 40, t);
    const double pass = 81.0 / LAYERS;
    printf("COLD hc nt=%-2u x81 per pass: median %.2f -> %.2f ms, best %.2f -> %.2f ms (best-case %.0f -> %.0f GB/s)\n", nt,
           pass * t[0].median, pass * t[1].median, pass * t[0].best, pass * t[1].best, bytes[0] / t[0].best * 1e-6, bytes[1] / t[1].best * 1e-6);
}

static void bench_gemm(uint32_t k, uint32_t n, uint32_t nt)
{
    enum { COPIES = 12 };
    id<MTLBuffer> w = random_matrices(1, n, k), wi = interleaved(w, 1, n, k), ws = copies(wi, COPIES), old = copies(w, COPIES);
    id<MTLBuffer> x = activations((size_t)nt * k), y = buffer((size_t)nt * n * 4), codes = buffer((size_t)nt * k), scales = buffer((size_t)nt * k / 8);
    const uint32_t cfg[4] = {k, n, nt, n}, groups = nt * k / 64, *c = cfg, *gc = &groups;
    id<MTLComputePipelineState> p32 = pipeline(prefill_lib, "q4_pf_gemm_q4a"), pf = pipeline(metal4_lib, "m4_gemm"), pq = pipeline(metal4_lib, "m4_i8_quantize"), pi = pipeline(metal4_lib, "m4_i8_gemm");
    const size_t stride = [wi length];
    const encode_t arms[3] = {
        ^(id<MTLComputeCommandEncoder> e) {
            for (size_t l = 0; l < COPIES; l++) encode(e, p32, c, 12, (arg_t[]){{old, l * stride}, {x, 0}, {y, 0}}, 3, (dispatch_t){MTLSizeMake((n + 63) / 64, (nt + 63) / 64, 1), 128});
        },
        ^(id<MTLComputeCommandEncoder> e) {
            for (size_t l = 0; l < COPIES; l++) encode(e, pf, c, 16, (arg_t[]){{ws, l * stride}, {x, 0}, {y, 0}}, 3, (dispatch_t){MTLSizeMake(n / 32, (nt + 15) / 16, 1), 128});
        },
        ^(id<MTLComputeCommandEncoder> e) {
            for (size_t l = 0; l < COPIES; l++) {
                encode(e, pq, gc, 4, (arg_t[]){{x, 0}, {codes, 0}, {scales, 0}}, 3, (dispatch_t){MTLSizeMake((groups + 127) / 128, 1, 1), 128});
                encode(e, pi, c, 12, (arg_t[]){{ws, l * stride}, {codes, 0}, {scales, 0}, {y, 0}}, 4, (dispatch_t){MTLSizeMake((n + 127) / 128, (nt + 31) / 32, 1), 128});
            }
        }};
    timing_t t[3];
    compare(arms, 3, 5, t);
    printf("COLD gemm %5ux%-5u nt=%-4u median msl32 %.3f | metal4 fp16 %.3f | metal4 int8+quantize %.3f ms (%.2fx fp16)\n", n, k, nt,
           t[0].median / COPIES, t[1].median / COPIES, t[2].median / COPIES, t[1].median / t[2].median);
}

static void bench_moe(moe_weights_t wi, uint32_t nt)
{
    moe_run_t m = moe_begin(nt, EXPERTS);
    const size_t act_n = (size_t)nt * SLOTS * 512;
    id<MTLBuffer> tok = buffer(nt * 32), slot = buffer(nt * 32), tiles = buffer((EXPERTS + nt) * 16);
    id<MTLBuffer> cc = buffer((size_t)nt * 2048), cs = buffer((size_t)nt * 256), ac = buffer(act_n), as = buffer(act_n / 8);
    id<MTLBuffer> cur = m.cur, act = m.act[0], out = m.out[0], top_w = m.top_w;
    const uint32_t n_tiles = fill_work_tiles(m.ids, nt, [tok contents], [slot contents], [tiles contents]);
    const uint32_t shexp_cfg[5] = {2048, 512, nt, 9 * 512, 8 * 512}, *sc = shexp_cfg, g_cur = nt * 32, g_act = nt * SLOTS * 8, *gcur = &g_cur, *gact = &g_act, *ntp = &nt;
    id<MTLComputePipelineState> fg = pipeline(metal4_lib, "m4_pf_moe_gate_up"), fs = pipeline(metal4_lib, "m4_swiglu"), fd = pipeline(metal4_lib, "m4_pf_moe_down"), fsd = pipeline(metal4_lib, "m4_pf_shexp_down");
    id<MTLComputePipelineState> pq = pipeline(metal4_lib, "m4_i8_quantize"), ig = pipeline(metal4_lib, "m4_i8_moe_gate_up"), is = pipeline(metal4_lib, "m4_i8_swiglu"), dn = pipeline(metal4_lib, "m4_i8_moe_down"), isd = pipeline(metal4_lib, "m4_i8_shexp_down");
    const encode_t f_gu = ^(id<MTLComputeCommandEncoder> e) {
        encode(e, fg, NULL, 0, (arg_t[]){{wi.gate, 0}, {wi.up, 0}, {cur, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {act, 0}}, 7, (dispatch_t){MTLSizeMake(16, n_tiles, 1), 128});
        encode(e, fs, sc, 20, (arg_t[]){{wi.sgate, 0}, {wi.sup, 0}, {cur, 0}, {act, 0}}, 4, (dispatch_t){MTLSizeMake(16, (nt + 15) / 16, 1), 128});
    };
    const encode_t f_dn = ^(id<MTLComputeCommandEncoder> e) {
        encode(e, fd, NULL, 0, (arg_t[]){{wi.down, 0}, {act, 0}, {top_w, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {out, 0}}, 7, (dispatch_t){MTLSizeMake(32, n_tiles, 1), 64});
        encode(e, fsd, ntp, 4, (arg_t[]){{wi.sdown, 0}, {act, 0}, {top_w, 0}, {out, 0}}, 4, (dispatch_t){MTLSizeMake(32, (nt + 15) / 16, 1), 64});
    };
    const encode_t i_gu = ^(id<MTLComputeCommandEncoder> e) {
        encode(e, pq, gcur, 4, (arg_t[]){{cur, 0}, {cc, 0}, {cs, 0}}, 3, (dispatch_t){MTLSizeMake((g_cur + 127) / 128, 1, 1), 128});
        encode(e, ig, NULL, 0, (arg_t[]){{wi.gate, 0}, {wi.up, 0}, {cc, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {act, 0}, {cs, 0}}, 8, (dispatch_t){MTLSizeMake(16, n_tiles, 1), 128});
        encode(e, is, sc, 20, (arg_t[]){{wi.sgate, 0}, {wi.sup, 0}, {cc, 0}, {cs, 0}, {act, 0}}, 5, (dispatch_t){MTLSizeMake(4, (nt + 31) / 32, 1), 128});
    };
    const encode_t i_dn = ^(id<MTLComputeCommandEncoder> e) {
        encode(e, pq, gact, 4, (arg_t[]){{act, 0}, {ac, 0}, {as, 0}}, 3, (dispatch_t){MTLSizeMake((g_act + 127) / 128, 1, 1), 128});
        encode(e, dn, NULL, 0, (arg_t[]){{wi.down, 0}, {ac, 0}, {top_w, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {out, 0}, {as, 0}}, 8, (dispatch_t){MTLSizeMake(32, n_tiles, 1), 64});
        encode(e, isd, ntp, 4, (arg_t[]){{wi.sdown, 0}, {ac, 0}, {top_w, 0}, {out, 0}, {as, 0}}, 5, (dispatch_t){MTLSizeMake(32, (nt + 31) / 32, 1), 64});
    };
    timing_t gu[2], down[2];
    compare((const encode_t[]){f_gu, i_gu}, 2, 5, gu);
    compare((const encode_t[]){f_dn, i_dn}, 2, 5, down);
    printf("COLD pf moe nt=%-4u tiles=%-3u median gate/up fp16 %.3f -> int8 %.3f ms (%.2fx) | down fp16 %.3f -> int8 %.3f ms (%.2fx)\n", nt, n_tiles,
           gu[0].median, gu[1].median, gu[0].median / gu[1].median, down[0].median, down[1].median, down[0].median / down[1].median);
    free(m.ids);
}

static id<MTLLibrary> library(const char *path, MTLLanguageVersion version)
{
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    opts.languageVersion = version;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path] encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:opts error:&err] : nil;
    if (!lib) { fprintf(stderr, "%s: %s\n", path, [[err localizedDescription] UTF8String]); exit(1); }
    return lib;
}

static void check_layout(const char *probe)
{
    id<MTLBuffer> bad = buffer(128);
    dispatch(pipeline(metal4_lib, probe), NULL, 0, (arg_t[]){{bad, 0}}, 1, (dispatch_t){MTLSizeMake(1, 1, 1), 32}, 1);
    uint32_t mismatches = 0;
    for (int i = 0; i < 32; i++) mismatches += ((uint32_t *)[bad contents])[i];
    printf("%s mismatches: %u\n", probe, mismatches);
    failures += mismatches != 0;
}

static const uint32_t rows[] = {1, 3, 8, 13, 16};

static void run_gemm(void)
{
    for (int i = 0; i < 5; i++) test_gemm(2048, 12288, rows[i]);
    test_gemm(10240, 2048, 8);
    test_gemm(6144, 2048, 8);
    test_gemm(2048, 12288, 48);
    test_gemm(2048, 512, 90);
    for (int i = 0; i < 5; i++) test_ssm_out(rows[i]);
    test_swiglu(8);
    test_swiglu(5);
}

static void run_hyper_connections(void)
{
    for (int i = 0; i < 5; i++) test_hyper_connection(260, rows[i]);
    test_hyper_connection(256, 8);
    test_hyper_connection(260, 57);
    for (int i = 0; i < 5; i++) test_hyper_connection_q8(260, rows[i]);
    test_hyper_connection_q8(256, 1);
    test_hyper_connection_q8(260, 57);
}

static void run_moe(void)
{
    const moe_weights_t w = moe_random(), wi = moe_interleaved(w);
    for (int i = 0; i < 5; i++) test_moe_decode(w, wi, rows[i]);
    test_moe_prefill(w, wi, 48);
    test_moe_prefill(w, wi, 300);
}

static void run_int8(void)
{
    const moe_weights_t w = moe_random(), wi = moe_interleaved(w);
    test_i8_gemm(2048, 12288, 48);
    test_i8_gemm(2048, 512, 17);
    test_i8_gemm(4096, 2048, 90);
    test_i8_gemm(2048, 256, 33);
    test_i8_moe(w, wi, 48);
    test_i8_moe(w, wi, 300);
}

static void run_benchmarks(void)
{
    const uint32_t lengths[] = {16, 32, 48, 96, 256, 1024};
    const moe_weights_t wi = moe_random();
    bench_hc(1);
    bench_hc(8);
    bench_hc(16);
    for (int i = 0; i < 6; i++) bench_gemm(2048, 12288, lengths[i]);
    for (int i = 0; i < 6; i++) bench_gemm(4096, 2048, lengths[i]);
    for (int i = 0; i < 6; i++) bench_moe(wi, lengths[i]);
}

int main(int argc, char **argv)
{
    const char *group = argc > 1 ? argv[1] : NULL;
    int (^selected)(const char *) = ^(const char *name) { return group == NULL || strcmp(group, name) == 0; };
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        if (@available(macOS 26.0, *)) {
            metal4_lib = library("src/metal/qwen4_metal4.metal", (MTLLanguageVersion)(4 << 16));
        } else {
            printf("SKIP: Metal 4 needs macOS 26\n");
            return 0;
        }
        spec_lib = library("src/metal/qwen4_spec.metal", MTLLanguageVersion3_2);
        prefill_lib = library("src/metal/qwen4_prefill.metal", MTLLanguageVersion3_2);
        srand(7);
        check_layout("m4_layout_probe");
        check_layout("m4_layout_probe_i8");

        if (selected("gemm")) run_gemm();
        if (selected("hc")) run_hyper_connections();
        if (selected("moe")) run_moe();
        if (selected("int8")) run_int8();
        if (selected("bench")) run_benchmarks();
        printf("%s (%s, %d failures)\n", failures ? "FAILED" : "ALL PASS", group ? group : "all groups", failures);
    }
    return failures != 0;
}
