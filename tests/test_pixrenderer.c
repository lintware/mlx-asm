#define _POSIX_C_SOURCE 200809L
#include "pixrenderer.h"
#include "safetensors.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_near(const char *name, double got, double want, double tol)
{
    if (fabs(got - want) > tol) {
        fprintf(stderr, "FAIL %s: got=%.9f want=%.9f diff=%.9e tol=%.9e\n", name, got, want, fabs(got - want), tol);
        return 1;
    }
    return 0;
}

static int test_schedule(void)
{
    int fail = 0;
    float t4[5];
    uint32_t n4 = pixr_interval_times(4u, 5.0f, 0.1f, t4);
    if (n4 != 5u) return 1;
    fail |= check_near("t4[0]", t4[0], 1.0, 1e-6);
    fail |= check_near("t4[4]", t4[4], 0.0, 1e-6);
    if (!(t4[0] > t4[1] && t4[1] > t4[2] && t4[2] > t4[3] && t4[3] > t4[4])) return 1;

    float t3[4];
    uint32_t n3 = pixr_interval_times(3u, 5.0f, 0.1f, t3);
    if (n3 != 4u) return 1;
    fail |= check_near("t3[0]", t3[0], 1.0, 1e-6);
    fail |= check_near("t3[3]", t3[3], 0.0, 1e-6);

    float coeffs[128];
    pixr_interval_coefficients(1000.0f, 0.0f, 128u, 5.0f, coeffs);
    double sum = 0.0;
    for (uint32_t i = 0; i < 128u; i++) sum += coeffs[i];
    fail |= check_near("interval_coeffs_sum", sum, 1.0, 1e-4);

    pixr_interval_coefficients(0.0f, 0.0f, 128u, 5.0f, coeffs);
    fail |= check_near("point_coeff_end", coeffs[127], 1.0, 1e-6);
    fail |= check_near("point_coeff_start", coeffs[0], 0.0, 1e-6);

    pixr_config_t cfg;
    pixr_config_defaults(&cfg);
    float pairs[PIXR_MAX_INTERVAL_MAPS][2];
    uint32_t np = pixr_head_intervals(&cfg, pairs, PIXR_MAX_INTERVAL_MAPS);
    if (np != 8u) {
        fprintf(stderr, "FAIL head_intervals count: got %u want 8\n", np);
        return 1;
    }
    fail |= check_near("pair0_start", pairs[0][0], 0.0, 1e-6);
    fail |= check_near("pair0_end", pairs[0][1], 0.0, 1e-6);
    return fail;
}

static int test_memory_plan(void)
{
    pixr_mem_plan_t p;
    pixr_mem_plan_init(&p, 880u, 3u, 9u, 1, 38u, -1);
    if (p.slot_frames != 3u || p.ring_frames != 12u || p.total_kv_frames != 31u) {
        fprintf(stderr, "FAIL steady plan: slot=%u ring=%u total=%u\n", p.slot_frames, p.ring_frames, p.total_kv_frames);
        return 1;
    }
    pixr_mem_plan_reference(&p);
    if (p.n_writes != 1u || p.writes[0].dst_start != 0u || p.writes[0].count != 880u) return 1;
    if (p.n_reads != 1u || p.reads[0].start != 0u || p.reads[0].count != 880u) return 1;

    uint32_t new_off = 0;
    int follow = pixr_mem_plan_structure(&p, 0u, 3u, &new_off);
    if (follow != 0 || p.n_reads != 1u || p.reads[0].count != 4u * 880u) return 1;

    pixr_mem_plan_video(&p, 5u, 3u);
    uint32_t read_toks = 0;
    for (uint32_t i = 0; i < p.n_reads; i++) read_toks += p.reads[i].count;
    if (read_toks != 31u * 880u) {
        fprintf(stderr, "FAIL steady video read_toks=%u want=%u\n", read_toks, 31u * 880u);
        return 1;
    }

    follow = pixr_mem_plan_structure(&p, 13u, 3u, &new_off);
    if (follow != 1 || new_off != 1u) {
        fprintf(stderr, "FAIL follow trigger: follow=%d off=%u\n", follow, new_off);
        return 1;
    }

    pixr_mem_plan_t pf;
    pixr_mem_plan_init(&pf, 880u, 3u, 4u, 1, 38u, -1);
    if (pf.slot_frames != 1u || pf.ring_frames != 7u || pf.total_kv_frames != 21u) {
        fprintf(stderr, "FAIL fast plan: slot=%u ring=%u total=%u\n", pf.slot_frames, pf.ring_frames, pf.total_kv_frames);
        return 1;
    }
    pixr_mem_plan_video(&pf, 5u, 3u);
    uint32_t fast_toks = 0;
    for (uint32_t i = 0; i < pf.n_reads; i++) fast_toks += pf.reads[i].count;
    if (fast_toks != 21u * 880u) {
        fprintf(stderr, "FAIL fast video read_toks=%u want=%u\n", fast_toks, 21u * 880u);
        return 1;
    }
    return 0;
}

static int test_rotary_and_kv_quant(void)
{
    uint32_t pos[2] = {16u, 17u};
    float *ct = malloc(2u * 4u * 6u * 64u * sizeof(float));
    float *st = malloc(2u * 4u * 6u * 64u * sizeof(float));
    pixr_rotary_frames(128u, 4u, 6u, pos, 2u, ct, st);
    int fail = 0;
    for (size_t i = 0; i < 2u * 4u * 6u * 64u; i++) {
        double n2 = (double)ct[i] * ct[i] + (double)st[i] * st[i];
        if (fabs(n2 - 1.0) > 1e-5) { fail = 1; break; }
    }
    free(ct);
    free(st);

    float row[128];
    uint64_t rng = 42ULL;
    pixr_randn_fill(&rng, row, 128u);
    int8_t q[128];
    float sc = 0.0f;
    pixr_cpu_quantize_kv_row(row, 128u, 44u, q, &sc);
    float turn_c[22], turn_s[22];
    pixr_rotary_time_turn(128u, 7u, turn_c, turn_s);
    for (uint32_t k = 0; k < 22u; k++) {
        float a = row[2u * k], b = row[2u * k + 1u];
        float ra = a * turn_c[k] - b * turn_s[k];
        float rb = a * turn_s[k] + b * turn_c[k];
        if (fabsf(ra) > 127.0f * sc + 1e-4f || fabsf(rb) > 127.0f * sc + 1e-4f) {
            fprintf(stderr, "FAIL paired scale headroom at k=%u\n", k);
            fail = 1;
        }
    }
    return fail;
}

static int test_cpu_ops_and_refs(const char *wdir, const char *ref_npz)
{
    uint64_t rng = 123ULL;
    uint32_t S = 6u, KT = 10u, H = 2u, D = 16u;
    float Q[6 * 2 * 16], K[10 * 2 * 16], V[10 * 2 * 16], O1[6 * 2 * 16], O2[6 * 2 * 16];
    pixr_randn_fill(&rng, Q, sizeof(Q) / sizeof(float));
    pixr_randn_fill(&rng, K, sizeof(K) / sizeof(float));
    pixr_randn_fill(&rng, V, sizeof(V) / sizeof(float));
    pixr_range_t r1[1] = {{0u, 10u}};
    pixr_range_t r2[2] = {{0u, 4u}, {4u, 6u}};
    pixr_cpu_attention(Q, K, V, r1, 1u, S, KT, H, D, O1);
    pixr_cpu_attention(Q, K, V, r2, 2u, S, KT, H, D, O2);
    if (pixr_max_abs_f32(O1, O2, sizeof(O1) / sizeof(float)) > 1e-5f) {
        fprintf(stderr, "FAIL split range attention mismatch\n");
        return 1;
    }

    if (!wdir) wdir = getenv("PIXR_TEST_WEIGHTS");
    if (wdir) {
        pixr_config_t cfg;
        if (pixr_read_config(wdir, &cfg) != 0) {
            fprintf(stderr, "FAIL pixr_read_config(%s)\n", wdir);
            return 1;
        }
        if (cfg.dim != 3072u || cfg.ffn_dim != 14336u || cfg.num_layers != 30u) {
            fprintf(stderr, "FAIL parsed config mismatch\n");
            return 1;
        }
        char sdir[1024];
        snprintf(sdir, sizeof(sdir), "%s/streaming", wdir);
        st_model_t st;
        if (st_model_open_prefix(&st, sdir, "transformer") != 0) {
            fprintf(stderr, "FAIL st_model_open_prefix transformer\n");
            return 1;
        }
        const st_tensor_t *t0 = st_find(&st, "blocks.0.self_attn.q.weight");
        if (!t0) {
            fprintf(stderr, "FAIL missing blocks.0.self_attn.q.weight\n");
            st_model_close(&st);
            return 1;
        }
        st_model_close(&st);
    }

    if (!ref_npz) ref_npz = getenv("PIXR_TEST_REF");
    if (ref_npz) {
        pixr_array_t arr;
        if (pixr_npz_load(ref_npz, "latent_0", &arr) != 0) {
            fprintf(stderr, "FAIL pixr_npz_load latent_0\n");
            return 1;
        }
        if (arr.ndim != 5u || arr.shape[1] != 48u || arr.shape[2] != 3u) {
            fprintf(stderr, "FAIL latent_0 shape\n");
            pixr_array_free(&arr);
            return 1;
        }
        pixr_array_free(&arr);
    }
    return 0;
}

int main(int argc, char **argv)
{
    int fail = 0;
    const char *wdir = (argc >= 2) ? argv[1] : NULL;
    const char *ref_npz = (argc >= 3) ? argv[2] : NULL;
    fail |= test_schedule();
    fail |= test_memory_plan();
    fail |= test_rotary_and_kv_quant();
    fail |= test_cpu_ops_and_refs(wdir, ref_npz);
    if (fail) {
        fprintf(stderr, "test_pixrenderer: FAILED\n");
        return 1;
    }
    printf("test_pixrenderer: ALL PASSED\n");
    return 0;
}
