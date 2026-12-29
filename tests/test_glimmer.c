#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../src/hf_tokenizer.h"
#include "../src/safetensors.h"
#ifdef AI_HAS_METAL
#include "../src/glimmer.h"
#endif

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
        g_failures++; \
    } \
} while (0)

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#ifdef AI_HAS_METAL
static uint16_t f32_to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_f16(float f)
{
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static float f16_to_f32(uint16_t u)
{
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t next_u32(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static float next_f32(float amp)
{
    return ((float)(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * amp;
}

static double max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (isnan(d) || isinf(d)) return 1e9;
        if (d > m) m = d;
    }
    return m;
}
#endif

/* ============================================================================
 * Safetensors Writer Helper for Synthetic Tests
 * ============================================================================ */

typedef struct {
    char       name[128];
    const char *dtype;
    uint64_t   shape[4];
    uint32_t   ndim;
    const void *data;
    size_t     nbytes;
} st_write_entry_t;

static int write_safetensors_file_mod(const char *path, const st_write_entry_t *entries, size_t n, uint64_t target_mod4)
{
    const size_t cap = 262144;
    char *hdr = malloc(cap);
    if (!hdr) return -1;
    size_t pos = 0;
    int wr = snprintf(hdr + pos, cap - pos, "{");
    if (wr < 0 || (size_t)wr >= cap - pos) { free(hdr); return -1; }
    pos += (size_t)wr;
    uint64_t off = 0;
    for (size_t i = 0; i < n; i++) {
        const st_write_entry_t *e = &entries[i];
        wr = snprintf(hdr + pos, cap - pos, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                      i ? "," : "", e->name, e->dtype);
        if (wr < 0 || (size_t)wr >= cap - pos) { free(hdr); return -1; }
        pos += (size_t)wr;
        for (uint32_t d = 0; d < e->ndim; d++) {
            wr = snprintf(hdr + pos, cap - pos, "%s%llu",
                          d ? "," : "", (unsigned long long)e->shape[d]);
            if (wr < 0 || (size_t)wr >= cap - pos) { free(hdr); return -1; }
            pos += (size_t)wr;
        }
        uint64_t end_off = off + (uint64_t)e->nbytes;
        wr = snprintf(hdr + pos, cap - pos, "],\"data_offsets\":[%llu,%llu]}",
                      (unsigned long long)off, (unsigned long long)end_off);
        if (wr < 0 || (size_t)wr >= cap - pos) { free(hdr); return -1; }
        pos += (size_t)wr;
        off = end_off;
    }
    wr = snprintf(hdr + pos, cap - pos, "}");
    if (wr < 0 || (size_t)wr >= cap - pos) { free(hdr); return -1; }
    pos += (size_t)wr;
    while (((8ULL + pos) & 3ULL) != (target_mod4 & 3ULL)) {
        if (pos >= cap) { free(hdr); return -1; }
        hdr[pos++] = ' ';
    }

    FILE *f = fopen(path, "wb");
    if (!f) { free(hdr); return -1; }
    uint64_t hlen = (uint64_t)pos;
    fwrite(&hlen, 8, 1, f);
    fwrite(hdr, 1, pos, f);
    for (size_t i = 0; i < n; i++) {
        if (entries[i].nbytes > 0) fwrite(entries[i].data, 1, entries[i].nbytes, f);
    }
    fclose(f);
    free(hdr);
    return 0;
}

static int write_safetensors_file(const char *path, const st_write_entry_t *entries, size_t n)
{
    return write_safetensors_file_mod(path, entries, n, 0ULL);
}

static void rm_rf_tmp(const char *dir)
{
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf \"%s\"", dir);
    int rc = system(cmd);
    (void)rc;
}

/* ============================================================================
 * 1. Safetensors & HF Tokenizer Tests
 * ============================================================================ */

static void test_safetensors_extended(void)
{
    char dir[] = "/tmp/test_glimmer_st_XXXXXX";
    if (!mkdtemp(dir)) { CHECK(0); return; }

    uint32_t u32_data[4] = { 0x12345678u, 0x9ABCDEF0u, 42u, 7u };
    uint16_t u16_data[2] = { 1001u, 2002u };
    int64_t  i64_data[2] = { -1234567890123LL, 9876543210LL };
    uint8_t  bool_data[3] = { 1u, 0u, 1u };

    st_write_entry_t s0[] = {
        { "a.u32", "U32", {2, 2}, 2, u32_data, sizeof(u32_data) },
        { "b.u16", "U16", {2}, 1, u16_data, sizeof(u16_data) },
    };
    st_write_entry_t s1[] = {
        { "c.i64", "I64", {2}, 1, i64_data, sizeof(i64_data) },
        { "d.bool", "BOOL", {3}, 1, bool_data, sizeof(bool_data) },
    };

    char p0[512], p1[512], pidx[512];
    snprintf(p0, sizeof(p0), "%s/shard-00001.safetensors", dir);
    snprintf(p1, sizeof(p1), "%s/shard-00002.safetensors", dir);
    snprintf(pidx, sizeof(pidx), "%s/model.safetensors.index.json", dir);
    CHECK(write_safetensors_file(p0, s0, 2) == 0);
    CHECK(write_safetensors_file(p1, s1, 2) == 0);

    FILE *fi = fopen(pidx, "wb");
    CHECK(fi != NULL);
    if (fi) {
        fprintf(fi,
                "{\"metadata\":{},\"weight_map\":{"
                "\"a.u32\":\"shard-00001.safetensors\","
                "\"b.u16\":\"shard-00001.safetensors\","
                "\"c.i64\":\"shard-00002.safetensors\","
                "\"d.bool\":\"shard-00002.safetensors\"}}");
        fclose(fi);
    }

    st_model_t m;
    CHECK(st_model_open(&m, dir) == 0);
    CHECK(m.n_shards == 2);
    CHECK(m.n_tensors == 4);

    const st_tensor_t *ta = st_find(&m, "a.u32");
    const st_tensor_t *tb = st_find(&m, "b.u16");
    const st_tensor_t *tc = st_find(&m, "c.i64");
    const st_tensor_t *td = st_find(&m, "d.bool");
    CHECK(ta && ta->dtype == ST_U32 && ta->ndim == 2 && ta->shape[0] == 2 && ta->shape[1] == 2);
    CHECK(tb && tb->dtype == ST_U16 && tb->ndim == 1 && tb->shape[0] == 2);
    CHECK(tc && tc->dtype == ST_I64 && tc->ndim == 1 && tc->shape[0] == 2);
    CHECK(td && td->dtype == ST_BOOL && td->ndim == 1 && td->shape[0] == 3);
    if (ta) {
        const uint32_t *p = (const uint32_t *)st_tensor_ptr(&m, ta);
        CHECK(p[0] == 0x12345678u && p[3] == 7u);
    }
    if (tc) {
        int64_t v = 0;
        memcpy(&v, st_tensor_ptr(&m, tc), 8);
        CHECK(v == -1234567890123LL);
    }
    st_model_close(&m);

    /* Overflow header check */
    char pbad[512];
    snprintf(pbad, sizeof(pbad), "%s/bad.safetensors", dir);
    FILE *fb = fopen(pbad, "wb");
    if (fb) {
        uint64_t bad_len = UINT64_MAX - 2ULL;
        fwrite(&bad_len, 8, 1, fb);
        fwrite("{}", 1, 2, fb);
        fclose(fb);
    }
    CHECK(st_model_open(&m, pbad) != 0);

    {
        char bdir[] = "/tmp/test_glimmer_st_bad_XXXXXX";
        if (mkdtemp(bdir)) {
            char bidx[512];
            snprintf(bidx, sizeof(bidx), "%s/model.safetensors.index.json", bdir);
            FILE *bf = fopen(bidx, "wb");
            if (bf) {
                fprintf(bf, "{\"weight_map\":{\"x\":\".\"}}");
                fclose(bf);
            }
            CHECK(st_model_open(&m, bdir) != 0);

            bf = fopen(bidx, "wb");
            if (bf) {
                fprintf(bf, "{\"weight_map\":{\"x\":\"../escape.safetensors\"}}");
                fclose(bf);
            }
            CHECK(st_model_open(&m, bdir) != 0);

            bf = fopen(bidx, "wb");
            if (bf) {
                fprintf(bf, "{\"weight_map\":{\"x\":");
                fclose(bf);
            }
            CHECK(st_model_open(&m, bdir) != 0);
            rm_rf_tmp(bdir);
        } else {
            CHECK(0);
        }
    }

    rm_rf_tmp(dir);
    printf("[test] safetensors U32/U16/I64/BOOL + index + overflow/bad-index check: ok\n");
}

static void test_hf_tokenizer_synthetic_and_real(void)
{
    char dir[] = "/tmp/test_glimmer_tok_XXXXXX";
    if (!mkdtemp(dir)) { CHECK(0); return; }

    char tpath[512], cpath[512];
    snprintf(tpath, sizeof(tpath), "%s/tokenizer.json", dir);
    snprintf(cpath, sizeof(cpath), "%s/tokenizer_config.json", dir);

    FILE *ft = fopen(tpath, "wb");
    CHECK(ft != NULL);
    if (ft) {
        fprintf(ft, "{\"version\":\"1.0\",\"added_tokens\":["
                    "{\"id\":260,\"content\":\"<|bos|>\",\"special\":true},"
                    "{\"id\":261,\"content\":\"<|eos|>\",\"special\":true},"
                    "{\"id\":262,\"content\":\"<|eot|>\",\"special\":true},"
                    "{\"id\":263,\"content\":\"<|normal|>\",\"special\":false},"
                    "{\"id\":264,\"content\":\"ab\",\"special\":true}"
                    "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
        int extra = 256;
        for (int b = 0; b < 256; b++) {
            int cp = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))
                     ? b : extra++;
            fprintf(ft, "%s\"\\u%04x\":%d", b ? "," : "", (unsigned)cp, b);
        }
        fprintf(ft, ",\"he\":256,\"ll\":257,\"hel\":258,\"hello\":259,\"ab\":264");
        fprintf(ft, "},\"merges\":[[\"h\",\"e\"],\"l l\",\"he l\",\"hel l\",[\"a\",\"b\"]]}}");
        fclose(ft);
    }
    FILE *fc = fopen(cpath, "wb");
    if (fc) {
        fprintf(fc, "{\"bos_token\":\"<|bos|>\",\"eos_token_id\":[261,262]}");
        fclose(fc);
    }

    hf_tokenizer_t tok;
    CHECK(hf_tokenizer_load(&tok, dir) == 0);
    CHECK(tok.bos_id == 260);
    CHECK(hf_tokenizer_is_eos(&tok, 261) == 1);
    CHECK(hf_tokenizer_is_eos(&tok, 262) == 1);
    CHECK(hf_tokenizer_is_eos(&tok, 260) == 0);
    CHECK(tok.tok_special[260] == 1 && tok.tok_special[263] == 0 && tok.tok_special[264] == 1);
    CHECK(hf_tokenizer_encode(&tok, "hello", 5, NULL, 16, 0) == 0);

    const char *msg = "<|bos|>hello world!<|eot|>";
    int32_t ids[64];
    size_t n = hf_tokenizer_encode(&tok, msg, strlen(msg), ids, 64, 1);
    CHECK(n > 0 && ids[0] == 260 && ids[n - 1] == 262);
    char dec[256];
    size_t dn = 0;
    for (size_t i = 0; i < n && dn + 1 < sizeof(dec); i++) {
        dn += hf_tokenizer_decode_piece(&tok, ids[i], dec + dn, sizeof(dec) - 1 - dn);
    }
    dec[dn] = '\0';
    CHECK(strcmp(dec, msg) == 0);

    size_t na = hf_tokenizer_encode(&tok, "ab", 2, ids, 64, 0);
    CHECK(na == 2);
    for (size_t i = 0; i < na; i++) CHECK(ids[i] != 264);

    size_t ns = hf_tokenizer_encode(&tok, "<|bos|>", 7, ids, 64, 0);
    CHECK(ns > 1);
    for (size_t i = 0; i < ns; i++) CHECK(ids[i] != 260);
    hf_tokenizer_free(&tok);

    fc = fopen(cpath, "wb");
    if (fc) {
        fprintf(fc, "{\"bos_token\":\"unterminated");
        fclose(fc);
    }
    CHECK(hf_tokenizer_load(&tok, dir) == 0);
    hf_tokenizer_free(&tok);

    ft = fopen(tpath, "wb");
    if (ft) {
        fprintf(ft, "{\"version\":\"1.0\",\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"ab\":2},\"merges\":[[\"a\",\"b\"] \"garbage\"]}}");
        fclose(ft);
    }
    CHECK(hf_tokenizer_load(&tok, dir) != 0);

    rm_rf_tmp(dir);
    printf("[test] hf_tokenizer synthetic (merges, allow_special=0, special:false, malformed cfg/merges): ok\n");

    /* Real 30B checkpoint tokenizer + header-only inspection (opt-in via env vars for CI) */
    const char *real_model = getenv("MLXASM_GLIMMER_MODEL_DIR");
#ifdef AI_HAS_METAL
    const char *real_draft = getenv("MLXASM_GLIMMER_DRAFT_DIR");
#endif
    struct stat st;
    if (real_model && real_model[0] != '\0' && stat(real_model, &st) == 0 && S_ISDIR(st.st_mode)) {
        double t0 = now_sec();
        hf_tokenizer_t rtok;
        CHECK(hf_tokenizer_load(&rtok, real_model) == 0);
        double dt = now_sec() - t0;
        printf("[test] real 202k tokenizer load time: %.3fs (vocab=%u bos=%d eos=%d pad=%d)\n",
               dt, rtok.vocab_size, rtok.bos_id, rtok.eos_id, rtok.pad_id);
        CHECK(dt < 1.0);
        CHECK(rtok.vocab_size == 202048);
        CHECK(rtok.bos_id == 200000);
        CHECK(rtok.eos_id == 200001);
        CHECK(rtok.pad_id == 200018);

        const char *cases[] = {
            "Hello, world! I don't think 12345 is too big.\n\nNext line!",
            "<|begin_of_text|><|start|>user<|message|>Привет бро! 🚀 https://example.com/a/b<|eot|><|start|>assistant"
        };
        for (size_t c = 0; c < 2; c++) {
            int32_t tids[256];
            size_t tn = hf_tokenizer_encode(&rtok, cases[c], strlen(cases[c]), tids, 256, 1);
            CHECK(tn > 0);
            char out[1024];
            size_t on = 0;
            for (size_t i = 0; i < tn && on + 1 < sizeof(out); i++) {
                on += hf_tokenizer_decode_piece(&rtok, tids[i], out + on, sizeof(out) - 1 - on);
            }
            out[on] = '\0';
            CHECK(strcmp(out, cases[c]) == 0);
        }
        /* Anti-injection: allow_special = 0 must NOT emit 200000/200008 as special IDs */
        int32_t inj_ids[64];
        const char *inj = "<|begin_of_text|><|eot|>";
        size_t in_n = hf_tokenizer_encode(&rtok, inj, strlen(inj), inj_ids, 64, 0);
        CHECK(in_n > 2);
        for (size_t i = 0; i < in_n; i++) {
            CHECK(inj_ids[i] != 200000 && inj_ids[i] != 200008);
        }
        hf_tokenizer_free(&rtok);

#ifdef AI_HAS_METAL
        glimmer_model_desc_t md;
        CHECK(glimmer_inspect_model_dir(real_model, &md) == 0);
        CHECK(md.n_tensors == 2872);
        CHECK(md.n_shards == 4);
        CHECK(md.n_layers == 52);
        CHECK(md.n_quant_overrides == 300);
        CHECK(md.quant_bits == 4 && md.quant_group_size == 64);
        CHECK(strcmp(md.prefix, "language_model.model.") == 0);
        CHECK(strcmp(md.head_prefix, "lm_head") == 0);
        printf("[test] real 30B header inspection: %u tensors, %u shards, %u layers, %u quant overrides ok\n",
               md.n_tensors, md.n_shards, md.n_layers, md.n_quant_overrides);

        if (real_draft && real_draft[0] != '\0' && stat(real_draft, &st) == 0 && S_ISDIR(st.st_mode)) {
            glimmer_draft_desc_t dd;
            CHECK(glimmer_inspect_draft_dir(real_draft, &dd) == 0);
            CHECK(dd.n_tensors == 153);
            CHECK(dd.n_fq4_matrices == 36);
            CHECK(dd.n_bf16_tensors == 45);
            CHECK(dd.n_layers == 5);
            CHECK(dd.n_target_layers == 5);
            CHECK(dd.target_layer_ids[0] == 1 && dd.target_layer_ids[4] == 49);
            CHECK(dd.mask_token_id == 201818);
            CHECK(dd.quant_group_size == 256);
            CHECK(dd.n_eos == 2);
            printf("[test] real DFlash-2 draft inspection: %u tensors (%u fq4 + %u bf16), %u layers ok\n",
                   dd.n_tensors, dd.n_fq4_matrices, dd.n_bf16_tensors, dd.n_layers);
        }
#endif
    } else {
        printf("[test] real 30B checkpoint not present, skipping header-only real test\n");
    }
}

#ifdef AI_HAS_METAL

/* ============================================================================
 * 2. Double-Precision C Reference vs Metal GPU Parity
 * ============================================================================ */

static void ref_affine_matvec(int bits, int gs, int sdt,
                              const uint32_t *W, const void *S, const void *B,
                              const float *x, float *y, uint32_t N, uint32_t K)
{
    uint32_t pcols = K / (uint32_t)(32 / bits);
    uint32_t ngrp = K / (uint32_t)gs;
    uint32_t mask = (bits == 8) ? 0xFFu : 0xFu;
    for (uint32_t r = 0; r < N; r++) {
        double acc = 0.0;
        for (uint32_t c = 0; c < K; c++) {
            uint32_t pk = W[(size_t)r * pcols + (c / (uint32_t)(32 / bits))];
            uint32_t q = (pk >> ((c % (uint32_t)(32 / bits)) * (uint32_t)bits)) & mask;
            size_t g = (size_t)r * ngrp + (c / (uint32_t)gs);
            double s = (sdt == 0) ? bf16_to_f32(((const uint16_t *)S)[g])
                     : (sdt == 1) ? f16_to_f32(((const uint16_t *)S)[g])
                                  : ((const float *)S)[g];
            double b = (sdt == 0) ? bf16_to_f32(((const uint16_t *)B)[g])
                     : (sdt == 1) ? f16_to_f32(((const uint16_t *)B)[g])
                                  : ((const float *)B)[g];
            acc += ((double)q * s + b) * (double)x[c];
        }
        y[r] = (float)acc;
    }
}

static void ref_fq4_matvec(int gs, const uint8_t *W, const uint16_t *S, const uint16_t *O,
                           const float *x, float *y, uint32_t N, uint32_t K)
{
    uint32_t ngrp = K / (uint32_t)gs;
    for (uint32_t r = 0; r < N; r++) {
        double acc = 0.0;
        for (uint32_t c = 0; c < K; c++) {
            uint8_t byte = W[(size_t)r * (K / 2u) + (c >> 1)];
            uint32_t q = (c & 1u) ? (byte >> 4) : (byte & 0xFu);
            size_t g = (size_t)r * ngrp + (c / (uint32_t)gs);
            double s = (double)f16_to_f32(S[g]);
            double o = (double)f16_to_f32(O[g]);
            acc += (((double)q + o) * s) * (double)x[c];
        }
        y[r] = (float)acc;
    }
}

static void ref_rmsnorm(int mode, int w_dtype, const float *x, const void *w, float *out,
                        uint32_t T, uint32_t H, float eps)
{
    for (uint32_t t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * H;
        float *yr = out + (size_t)t * H;
        double sq = 0.0;
        for (uint32_t c = 0; c < H; c++) sq += (double)xr[c] * (double)xr[c];
        double inv = 1.0 / sqrt(sq / (double)H + (double)eps);
        for (uint32_t c = 0; c < H; c++) {
            double sc = 1.0;
            if (mode > 0) {
                double wv = (w_dtype == 0) ? bf16_to_f32(((const uint16_t *)w)[c])
                          : (w_dtype == 1) ? f16_to_f32(((const uint16_t *)w)[c])
                                           : ((const float *)w)[c];
                sc = (mode == 2) ? (1.0 + wv) : wv;
            }
            yr[c] = (float)((double)xr[c] * inv * sc);
        }
    }
}

static void ref_rope_half_split(const float *in, float *out, uint32_t T, uint32_t nh,
                                uint32_t hd, uint32_t start_pos, float theta)
{
    uint32_t half = hd >> 1;
    for (uint32_t t = 0; t < T; t++) {
        double pos = (double)(start_pos + t);
        for (uint32_t h = 0; h < nh; h++) {
            const float *iv = in + ((size_t)t * nh + h) * hd;
            float *ov = out + ((size_t)t * nh + h) * hd;
            for (uint32_t p = 0; p < half; p++) {
                double freq = 1.0 / pow((double)theta, (double)(2u * p) / (double)hd);
                double ang = pos * freq;
                double c = cos(ang), s = sin(ang);
                double x0 = iv[p], x1 = iv[p + half];
                ov[p] = (float)(x0 * c - x1 * s);
                ov[p + half] = (float)(x1 * c + x0 * s);
            }
        }
    }
}

static void ref_gated_attn(const float *q, const float *kc, const float *vc, const float *gate,
                           float *out, uint32_t q_pos, uint32_t nh, uint32_t nkvh,
                           uint32_t hd, uint32_t sw)
{
    uint32_t gqa = nh / nkvh;
    uint32_t kv_dim = nkvh * hd;
    uint32_t k0 = (sw > 0 && q_pos + 1 > sw) ? (q_pos + 1 - sw) : 0;
    double scale = 1.0 / sqrt((double)hd);
    for (uint32_t h = 0; h < nh; h++) {
        uint32_t kvh = h / gqa;
        const float *qp = q + (size_t)h * hd;
        double *scores = calloc(q_pos + 1, sizeof(double));
        double mx = -1e30;
        for (uint32_t kp = k0; kp <= q_pos; kp++) {
            const float *kptr = kc + (size_t)kp * kv_dim + (size_t)kvh * hd;
            double d = 0.0;
            for (uint32_t i = 0; i < hd; i++) d += (double)qp[i] * (double)kptr[i];
            scores[kp] = d * scale;
            if (scores[kp] > mx) mx = scores[kp];
        }
        double sum = 0.0;
        for (uint32_t kp = k0; kp <= q_pos; kp++) {
            scores[kp] = exp(scores[kp] - mx);
            sum += scores[kp];
        }
        for (uint32_t i = 0; i < hd; i++) {
            double acc = 0.0;
            for (uint32_t kp = k0; kp <= q_pos; kp++) {
                const float *vptr = vc + (size_t)kp * kv_dim + (size_t)kvh * hd;
                acc += (scores[kp] / sum) * (double)vptr[i];
            }
            double gv = gate[(size_t)h * hd + i];
            double sig = 1.0 / (1.0 + exp(-gv));
            out[(size_t)h * hd + i] = (float)(acc * sig);
        }
        free(scores);
    }
}

static void test_metal_kernel_parity(void)
{
    glimmer_test_ctx_t *tc = glimmer_test_ctx_create("src/metal/glimmer.metal");
    CHECK(tc != NULL);
    if (!tc) return;

    /* 1. affine4_matvec (N=19, K=128, gs=64, BF16 scales/biases) */
    {
        uint32_t N = 19, K = 128, gs = 64;
        uint32_t *W = malloc(N * (K / 8) * sizeof(uint32_t));
        uint16_t *S = malloc(N * (K / gs) * sizeof(uint16_t));
        uint16_t *B = malloc(N * (K / gs) * sizeof(uint16_t));
        float *x = malloc(K * sizeof(float));
        float *ref = calloc(N, sizeof(float)), *got = calloc(N, sizeof(float));
        for (size_t i = 0; i < N * (K / 8); i++) W[i] = next_u32();
        for (size_t i = 0; i < N * (K / gs); i++) {
            S[i] = f32_to_bf16(next_f32(0.1f));
            B[i] = f32_to_bf16(next_f32(0.2f));
        }
        for (uint32_t i = 0; i < K; i++) x[i] = next_f32(1.0f);
        ref_affine_matvec(4, gs, 0, W, S, B, x, ref, N, K);
        CHECK(glimmer_test_affine_matvec(tc, 4, gs, 0, W, S, B, x, got, N, K) == 0);
        double d = max_abs_diff_f32(ref, got, N);
        printf("  affine4_matvec     max_abs_diff=%.2e\n", d);
        CHECK(d < 1e-4);
        free(W); free(S); free(B); free(x); free(ref); free(got);
    }

    /* 2. affine8_matvec (N=17, K=128, gs=32, BF16 scales/biases) */
    {
        uint32_t N = 17, K = 128, gs = 32;
        uint32_t *W = malloc(N * (K / 4) * sizeof(uint32_t));
        uint16_t *S = malloc(N * (K / gs) * sizeof(uint16_t));
        uint16_t *B = malloc(N * (K / gs) * sizeof(uint16_t));
        float *x = malloc(K * sizeof(float));
        float *ref = calloc(N, sizeof(float)), *got = calloc(N, sizeof(float));
        for (size_t i = 0; i < N * (K / 4); i++) W[i] = next_u32();
        for (size_t i = 0; i < N * (K / gs); i++) {
            S[i] = f32_to_bf16(next_f32(0.01f));
            B[i] = f32_to_bf16(next_f32(0.1f));
        }
        for (uint32_t i = 0; i < K; i++) x[i] = next_f32(1.0f);
        ref_affine_matvec(8, gs, 0, W, S, B, x, ref, N, K);
        CHECK(glimmer_test_affine_matvec(tc, 8, gs, 0, W, S, B, x, got, N, K) == 0);
        double d = max_abs_diff_f32(ref, got, N);
        printf("  affine8_matvec     max_abs_diff=%.2e\n", d);
        CHECK(d < 1e-4);
        free(W); free(S); free(B); free(x); free(ref); free(got);
    }

    /* 3. affine4_embed */
    {
        uint32_t V = 16, H = 64, gs = 32, T = 4;
        uint32_t *W = malloc(V * (H / 8) * sizeof(uint32_t));
        uint16_t *S = malloc(V * (H / gs) * sizeof(uint16_t));
        uint16_t *B = malloc(V * (H / gs) * sizeof(uint16_t));
        int32_t toks[4] = { 3, 0, 15, 7 };
        float *ref = calloc(T * H, sizeof(float)), *got = calloc(T * H, sizeof(float));
        for (size_t i = 0; i < V * (H / 8); i++) W[i] = next_u32();
        for (size_t i = 0; i < V * (H / gs); i++) {
            S[i] = f32_to_bf16(next_f32(0.1f));
            B[i] = f32_to_bf16(next_f32(0.2f));
        }
        for (uint32_t t = 0; t < T; t++) {
            uint32_t tid = (uint32_t)toks[t];
            for (uint32_t c = 0; c < H; c++) {
                uint32_t pk = W[tid * (H / 8) + (c >> 3)];
                uint32_t q = (pk >> ((c & 7u) * 4u)) & 0xFu;
                size_t g = tid * (H / gs) + (c / gs);
                ref[t * H + c] = (float)q * bf16_to_f32(S[g]) + bf16_to_f32(B[g]);
            }
        }
        CHECK(glimmer_test_affine_embed(tc, 4, gs, 0, W, S, B, toks, got, T, V, H) == 0);
        double d = max_abs_diff_f32(ref, got, T * H);
        printf("  affine4_embed      max_abs_diff=%.2e\n", d);
        CHECK(d < 1e-4);
        free(W); free(S); free(B); free(ref); free(got);
    }

    /* 4. fractional_q4_matvec (N=15, K=256, gs=256) */
    {
        uint32_t N = 15, K = 256, gs = 256;
        uint8_t *W = malloc(N * (K / 2));
        uint16_t *S = malloc(N * (K / gs) * sizeof(uint16_t));
        uint16_t *O = malloc(N * (K / gs) * sizeof(uint16_t));
        float *x = malloc(K * sizeof(float));
        float *ref = calloc(N, sizeof(float)), *got = calloc(N, sizeof(float));
        for (size_t i = 0; i < N * (K / 2); i++) W[i] = (uint8_t)(next_u32() & 0xFFu);
        for (size_t i = 0; i < N * (K / gs); i++) {
            S[i] = f32_to_f16(next_f32(0.05f));
            O[i] = f32_to_f16(-7.5f + next_f32(0.5f));
        }
        for (uint32_t i = 0; i < K; i++) x[i] = next_f32(1.0f);
        ref_fq4_matvec(gs, W, S, O, x, ref, N, K);
        CHECK(glimmer_test_fq4_matvec(tc, gs, W, S, O, x, got, N, K) == 0);
        double d = max_abs_diff_f32(ref, got, N);
        printf("  fractional_q4_mv   max_abs_diff=%.2e\n", d);
        CHECK(d < 1e-4);
        free(W); free(S); free(O); free(x); free(ref); free(got);
    }

    /* 5. rmsnorm (unweighted 1e-5, weighted 1e-5, centered 1+w 1e-8) */
    {
        uint32_t T = 3, H = 128;
        float *x = malloc(T * H * sizeof(float));
        uint16_t *w = malloc(H * sizeof(uint16_t));
        float *ref = calloc(T * H, sizeof(float)), *got = calloc(T * H, sizeof(float));
        for (uint32_t i = 0; i < T * H; i++) x[i] = next_f32(2.0f);
        for (uint32_t i = 0; i < H; i++) w[i] = f32_to_bf16(next_f32(0.5f));

        ref_rmsnorm(0, 0, x, NULL, ref, T, H, 1e-5f);
        CHECK(glimmer_test_rmsnorm(tc, 0, 0, x, NULL, got, T, H, 1e-5f) == 0);
        double d0 = max_abs_diff_f32(ref, got, T * H);

        ref_rmsnorm(1, 0, x, w, ref, T, H, 1e-5f);
        CHECK(glimmer_test_rmsnorm(tc, 1, 0, x, w, got, T, H, 1e-5f) == 0);
        double d1 = max_abs_diff_f32(ref, got, T * H);

        ref_rmsnorm(2, 0, x, w, ref, T, H, 1e-8f);
        CHECK(glimmer_test_rmsnorm(tc, 2, 0, x, w, got, T, H, 1e-8f) == 0);
        double d2 = max_abs_diff_f32(ref, got, T * H);
        printf("  rmsnorm (0/1/2)    max_abs_diff=%.2e / %.2e / %.2e\n", d0, d1, d2);
        CHECK(d0 < 1e-4 && d1 < 1e-4 && d2 < 1e-4);
        free(x); free(w); free(ref); free(got);
    }

    /* 6. qk_norm_scale */
    {
        uint32_t T = 2, nh = 4, nkvh = 2, hd = 64;
        float *qi = malloc(T * nh * hd * sizeof(float));
        float *ki = malloc(T * nkvh * hd * sizeof(float));
        float *qr = calloc(T * nh * hd, sizeof(float)), *qg = calloc(T * nh * hd, sizeof(float));
        float *kr = calloc(T * nkvh * hd, sizeof(float)), *kg = calloc(T * nkvh * hd, sizeof(float));
        for (uint32_t i = 0; i < T * nh * hd; i++) qi[i] = next_f32(1.5f);
        for (uint32_t i = 0; i < T * nkvh * hd; i++) ki[i] = next_f32(1.5f);
        ref_rmsnorm(0, 0, qi, NULL, qr, T * nh, hd, 1e-5f);
        for (uint32_t i = 0; i < T * nh * hd; i++) qr[i] *= 3.87f;
        ref_rmsnorm(0, 0, ki, NULL, kr, T * nkvh, hd, 1e-5f);
        CHECK(glimmer_test_qk_norm_scale(tc, qi, ki, qg, kg, T, nh, nkvh, hd, 1e-5f, 3.87f) == 0);
        double dq = max_abs_diff_f32(qr, qg, T * nh * hd);
        double dk = max_abs_diff_f32(kr, kg, T * nkvh * hd);
        printf("  qk_norm_scale      max_abs_diff=%.2e / %.2e\n", dq, dk);
        CHECK(dq < 1e-4 && dk < 1e-4);
        free(qi); free(ki); free(qr); free(qg); free(kr); free(kg);
    }

    /* 7. rope_half_split */
    {
        uint32_t T = 3, nh = 4, hd = 64, sp = 17;
        float *in = malloc(T * nh * hd * sizeof(float));
        float *ref = calloc(T * nh * hd, sizeof(float)), *got = calloc(T * nh * hd, sizeof(float));
        for (uint32_t i = 0; i < T * nh * hd; i++) in[i] = next_f32(2.0f);
        ref_rope_half_split(in, ref, T, nh, hd, sp, 500000.0f);
        CHECK(glimmer_test_rope_half_split(tc, in, got, T, nh, hd, sp, 500000.0f) == 0);
        double d = max_abs_diff_f32(ref, got, T * nh * hd);
        printf("  rope_half_split    max_abs_diff=%.2e\n", d);
        CHECK(d < 1e-4);
        free(in); free(ref); free(got);
    }

    /* 8 & 9. gated_attn_sliding & gated_attn_full */
    {
        uint32_t q_pos = 7, nh = 4, nkvh = 2, hd = 64;
        uint32_t n_ctx = q_pos + 1;
        float *q = malloc(nh * hd * sizeof(float));
        float *kc = malloc(n_ctx * nkvh * hd * sizeof(float));
        float *vc = malloc(n_ctx * nkvh * hd * sizeof(float));
        float *gate = malloc(nh * hd * sizeof(float));
        float *ref = calloc(nh * hd, sizeof(float)), *got = calloc(nh * hd, sizeof(float));
        for (uint32_t i = 0; i < nh * hd; i++) { q[i] = next_f32(1.0f); gate[i] = next_f32(2.0f); }
        for (uint32_t i = 0; i < n_ctx * nkvh * hd; i++) { kc[i] = next_f32(1.0f); vc[i] = next_f32(1.0f); }

        ref_gated_attn(q, kc, vc, gate, ref, q_pos, nh, nkvh, hd, 4);
        CHECK(glimmer_test_gated_attn(tc, q, kc, vc, gate, got, q_pos, nh, nkvh, hd, 4) == 0);
        double ds = max_abs_diff_f32(ref, got, nh * hd);

        ref_gated_attn(q, kc, vc, gate, ref, q_pos, nh, nkvh, hd, 0);
        CHECK(glimmer_test_gated_attn(tc, q, kc, vc, gate, got, q_pos, nh, nkvh, hd, 0) == 0);
        double df = max_abs_diff_f32(ref, got, nh * hd);

        printf("  gated_attn_sliding max_abs_diff=%.2e\n", ds);
        printf("  gated_attn_full    max_abs_diff=%.2e\n", df);
        CHECK(ds < 1e-4 && df < 1e-4);
        free(q); free(kc); free(vc); free(gate); free(ref); free(got);
    }

    /* 10. swiglu */
    {
        uint32_t N = 512;
        float *g = malloc(N * sizeof(float)), *u = malloc(N * sizeof(float));
        float *ref = calloc(N, sizeof(float)), *got = calloc(N, sizeof(float));
        for (uint32_t i = 0; i < N; i++) { g[i] = next_f32(3.0f); u[i] = next_f32(2.0f); }
        for (uint32_t i = 0; i < N; i++) {
            double gv = g[i];
            ref[i] = (float)((gv / (1.0 + exp(-gv))) * (double)u[i]);
        }
        CHECK(glimmer_test_swiglu(tc, g, u, got, N) == 0);
        double d = max_abs_diff_f32(ref, got, N);
        printf("  swiglu             max_abs_diff=%.2e\n", d);
        CHECK(d < 1e-4);
        free(g); free(u); free(ref); free(got);
    }

    /* 11. softcap */
    {
        uint32_t N = 1024;
        float *ref = malloc(N * sizeof(float)), *got = malloc(N * sizeof(float));
        double mult = 0.19611613513818404;
        float cap = 20.0f;
        for (uint32_t i = 0; i < N; i++) {
            float v = next_f32(200.0f);
            got[i] = v;
            ref[i] = (float)((double)cap * tanh((mult * (double)v) / (double)cap));
        }
        CHECK(glimmer_test_softcap(tc, got, N, mult, cap) == 0);
        double d = max_abs_diff_f32(ref, got, N);
        printf("  softcap            max_abs_diff=%.2e\n", d);
        CHECK(d < 1e-4);
        for (uint32_t i = 0; i < N; i++) CHECK(fabsf(got[i]) <= cap + 1e-5f);
        free(ref); free(got);
    }

    /* 12. fast affine4 g64 matvec (T=1), reg-MMA (T=8), GEMM (T=64) with aligned & unaligned offsets */
    {
        uint32_t N = 128, K = 256, gs = 64, Tmax = 64;
        uint32_t *W = malloc((size_t)N * (K / 8u) * sizeof(uint32_t));
        uint16_t *S = malloc((size_t)N * (K / gs) * sizeof(uint16_t));
        uint16_t *B = malloc((size_t)N * (K / gs) * sizeof(uint16_t));
        float *X = malloc((size_t)Tmax * K * sizeof(float));
        float *ref = calloc((size_t)Tmax * N, sizeof(float));
        float *got = calloc((size_t)Tmax * N, sizeof(float));
        for (size_t i = 0; i < (size_t)N * (K / 8u); i++) W[i] = next_u32();
        for (size_t i = 0; i < (size_t)N * (K / gs); i++) {
            S[i] = f32_to_bf16(next_f32(0.05f));
            B[i] = f32_to_bf16(next_f32(0.1f));
        }
        for (size_t i = 0; i < (size_t)Tmax * K; i++) X[i] = next_f32(1.0f);
        for (uint32_t t = 0; t < Tmax; t++) {
            ref_affine_matvec(4, gs, 0, W, S, B, X + (size_t)t * K, ref + (size_t)t * N, N, K);
        }

        double max_mv = 0.0;
        for (uint32_t wo = 0; wo < 4u; wo++) {
            uint32_t so = wo ? 1u : 0u;
            CHECK(glimmer_test_affine_op_off(tc, 4, gs, 0, W, S, B, X, got, 64u, K, 1u, wo, so) == 0);
            double d = max_abs_diff_f32(ref, got, 64u);
            if (d > max_mv) max_mv = d;
        }
        printf("  affine4_g64_mv4r   max_abs_diff=%.2e (w_off=0..3, s_off=0..1)\n", max_mv);
        CHECK(max_mv < 1e-4);

        double max_rm = 0.0;
        for (uint32_t wo = 0; wo < 2u; wo++) {
            CHECK(glimmer_test_affine_op_off(tc, 4, gs, 0, W, S, B, X, got, 64u, K, 8u, wo, wo) == 0);
            double d = 0.0;
            for (uint32_t t = 0; t < 8u; t++) {
                double dt = max_abs_diff_f32(ref + (size_t)t * N, got + (size_t)t * 64u, 64u);
                if (dt > d) d = dt;
            }
            if (d > max_rm) max_rm = d;
        }
        printf("  affine4_g64_regmma max_abs_diff=%.2e (T=8, w_off=0..1)\n", max_rm);
        CHECK(max_rm < 5e-3);

        double max_gm = 0.0;
        for (uint32_t wo = 0; wo < 2u; wo++) {
            CHECK(glimmer_test_affine_op_off(tc, 4, gs, 0, W, S, B, X, got, N, K, 64u, wo, wo) == 0);
            double d = max_abs_diff_f32(ref, got, (size_t)64u * N);
            if (d > max_gm) max_gm = d;
        }
        printf("  affine4_g64_gemm   max_abs_diff=%.2e (T=64, w_off=0..1)\n", max_gm);
        CHECK(max_gm < 5e-3);

        double max_sb = 0.0;
        for (uint32_t wo = 0; wo < 2u; wo++) {
            CHECK(glimmer_test_affine4_n16_sb_h(tc, W, S, B, X, got, N, K, 8u, wo, wo) == 0);
            double d = max_abs_diff_f32(ref, got, (size_t)8u * N);
            if (d > max_sb) max_sb = d;
        }
        printf("  affine4_n16_sb_h   max_abs_diff=%.2e (T=8, w_off=0..1)\n", max_sb);
        CHECK(max_sb < 5e-3);

        uint32_t h_ts[5] = { 1u, 8u, 12u, 40u, 64u };
        double max_af4_h = 0.0;
        for (int ti = 0; ti < 5; ti++) {
            uint32_t t_cur = h_ts[ti];
            for (uint32_t c = 0; c < 3u; c++) {
                uint32_t wo = (c == 2u) ? 1u : 0u;
                uint32_t so = (c == 0u) ? 0u : 1u;
                CHECK(glimmer_test_affine_h_op_off(tc, 4, gs, 0, W, S, B, X, got, N, K, t_cur, wo, so) == 0);
                double d = max_abs_diff_f32(ref, got, (size_t)t_cur * N);
                if (d > max_af4_h) max_af4_h = d;
            }
        }
        printf("  affine4_h_paths    max_abs_diff=%.2e (T=1/8/12/40/64, aligned+unaligned)\n", max_af4_h);
        CHECK(max_af4_h < 6e-3);

        free(W); free(S); free(B); free(X); free(ref); free(got);
    }

    {
        uint32_t N = 128, K = 256, gs = 64, Tmax = 40;
        uint32_t *W = malloc((size_t)N * (K / 4u) * sizeof(uint32_t));
        uint16_t *S = malloc((size_t)N * (K / gs) * sizeof(uint16_t));
        uint16_t *B = malloc((size_t)N * (K / gs) * sizeof(uint16_t));
        float *X = malloc((size_t)Tmax * K * sizeof(float));
        float *ref = calloc((size_t)Tmax * N, sizeof(float));
        float *got = calloc((size_t)Tmax * N, sizeof(float));
        for (size_t i = 0; i < (size_t)N * (K / 4u); i++) W[i] = next_u32();
        for (size_t i = 0; i < (size_t)N * (K / gs); i++) {
            S[i] = f32_to_bf16(next_f32(0.01f));
            B[i] = f32_to_bf16(next_f32(0.1f));
        }
        for (size_t i = 0; i < (size_t)Tmax * K; i++) X[i] = next_f32(1.0f);
        for (uint32_t t = 0; t < Tmax; t++) {
            ref_affine_matvec(8, gs, 0, W, S, B, X + (size_t)t * K, ref + (size_t)t * N, N, K);
        }
        uint32_t ts8[4] = { 1u, 8u, 12u, 40u };
        double max_af8_h = 0.0;
        for (int ti = 0; ti < 4; ti++) {
            uint32_t t_cur = ts8[ti];
            for (uint32_t c = 0; c < 3u; c++) {
                uint32_t wo = (c == 2u) ? 1u : 0u;
                uint32_t so = (c == 0u) ? 0u : 1u;
                CHECK(glimmer_test_affine_h_op_off(tc, 8, gs, 0, W, S, B, X, got, N, K, t_cur, wo, so) == 0);
                double d = max_abs_diff_f32(ref, got, (size_t)t_cur * N);
                if (d > max_af8_h) max_af8_h = d;
            }
        }
        printf("  affine8_g64_h      max_abs_diff=%.2e (T=1/8/12/40, w0s1+unaligned)\n", max_af8_h);
        CHECK(max_af8_h < 8e-3);
        free(W); free(S); free(B); free(X); free(ref); free(got);
    }

    {
        uint32_t q_pos = 3, nh = 4, nkvh = 2, hd = 128;
        uint32_t n_ctx = q_pos + 1u;
        float *q = malloc(nh * hd * sizeof(float));
        float *kc = malloc(n_ctx * nkvh * hd * sizeof(float));
        float *vc = malloc(n_ctx * nkvh * hd * sizeof(float));
        float *gate = malloc(nh * hd * sizeof(float));
        float *ref = calloc(nh * hd, sizeof(float)), *got = calloc(nh * hd, sizeof(float));
        for (uint32_t i = 0; i < nh * hd; i++) { q[i] = next_f32(1.0f); gate[i] = next_f32(2.0f); }
        for (uint32_t i = 0; i < n_ctx * nkvh * hd; i++) { kc[i] = next_f32(1.0f); vc[i] = next_f32(1.0f); }
        ref_gated_attn(q, kc, vc, gate, ref, q_pos, nh, nkvh, hd, 0);
        CHECK(glimmer_test_gated_attn_sk(tc, q, kc, vc, gate, got, q_pos, nh, nkvh, hd, 0, 8u) == 0);
        double dsk = max_abs_diff_f32(ref, got, nh * hd);
        printf("  gated_attn_sk_edge max_abs_diff=%.2e (q_pos=3, n_splits=8)\n", dsk);
        CHECK(dsk < 1e-2);
        free(q); free(kc); free(vc); free(gate); free(ref); free(got);
    }

    /* 13. fq4 ks4/t16/gemm FP16-activation kernels (T=8, T=12, w_off=0..1) */
    {
        uint32_t N = 64, K = 256, gs = 256, Tmax = 12;
        uint8_t *W = malloc((size_t)N * (K / 2u));
        uint16_t *S = malloc((size_t)N * sizeof(uint16_t));
        uint16_t *O = malloc((size_t)N * sizeof(uint16_t));
        float *X = malloc((size_t)Tmax * K * sizeof(float));
        float *ref = calloc((size_t)Tmax * N, sizeof(float));
        float *got = calloc((size_t)Tmax * N, sizeof(float));
        for (size_t i = 0; i < (size_t)N * (K / 2u); i++) W[i] = (uint8_t)(next_u32() & 0xFFu);
        for (size_t i = 0; i < N; i++) {
            S[i] = f32_to_f16(next_f32(0.05f));
            O[i] = f32_to_f16(-7.5f + next_f32(0.5f));
        }
        for (size_t i = 0; i < (size_t)Tmax * K; i++) X[i] = next_f32(1.0f);
        for (uint32_t t = 0; t < Tmax; t++) {
            ref_fq4_matvec(gs, W, S, O, X + (size_t)t * K, ref + (size_t)t * N, N, K);
        }
        double max_f8 = 0.0, max_f12 = 0.0;
        for (uint32_t wo = 0; wo < 2u; wo++) {
            CHECK(glimmer_test_fq4_ks4_h(tc, gs, W, S, O, X, got, N, K, 8u, wo) == 0);
            double d8 = max_abs_diff_f32(ref, got, (size_t)8u * N);
            if (d8 > max_f8) max_f8 = d8;
            CHECK(glimmer_test_fq4_ks4_h(tc, gs, W, S, O, X, got, N, K, 12u, wo) == 0);
            double d12 = max_abs_diff_f32(ref, got, (size_t)12u * N);
            if (d12 > max_f12) max_f12 = d12;
        }
        printf("  fq4_ks4_h          max_abs_diff=%.2e / %.2e (T=8 / T=12, w_off=0..1)\n", max_f8, max_f12);
        CHECK(max_f8 < 5e-3 && max_f12 < 5e-3);
        free(W); free(S); free(O); free(X); free(ref); free(got);
    }

    /* 14. draft GQA-16 d=128 split-K FlashAttention (causal=0 and causal=1) */
    {
        uint32_t rows = 8, ctx_len = 96, nh = 32, nkvh = 2, hd = 128, gqa = nh / nkvh;
        uint32_t kv_dim = nkvh * hd;
        float *Q = malloc((size_t)rows * nh * hd * sizeof(float));
        uint16_t *KV = malloc((size_t)ctx_len * 2u * kv_dim * sizeof(uint16_t));
        float *blkK = malloc((size_t)rows * kv_dim * sizeof(float));
        float *blkV = malloc((size_t)rows * kv_dim * sizeof(float));
        float *ref = calloc((size_t)rows * nh * hd, sizeof(float));
        float *got = calloc((size_t)rows * nh * hd, sizeof(float));
        for (size_t i = 0; i < (size_t)rows * nh * hd; i++) Q[i] = next_f32(0.5f);
        for (size_t i = 0; i < (size_t)ctx_len * 2u * kv_dim; i++) KV[i] = f32_to_bf16(next_f32(0.5f));
        for (size_t i = 0; i < (size_t)rows * kv_dim; i++) { blkK[i] = next_f32(0.5f); blkV[i] = next_f32(0.5f); }
        double scale = 1.0 / sqrt((double)hd);
        double max_c0 = 0.0, max_c1 = 0.0;
        for (int causal = 0; causal <= 1; causal++) {
            uint32_t total_k = ctx_len + rows;
            double *scores = malloc(total_k * sizeof(double));
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t k_lim = causal ? (ctx_len + r + 1u) : total_k;
                for (uint32_t h = 0; h < nh; h++) {
                    uint32_t kvh = h / gqa;
                    const float *qp = Q + ((size_t)r * nh + h) * hd;
                    double mx = -1e30;
                    for (uint32_t kp = 0; kp < k_lim; kp++) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < hd; d++) {
                            double kv = (kp < ctx_len)
                                ? (double)bf16_to_f32(KV[(size_t)kp * 2u * kv_dim + kvh * hd + d])
                                : (double)blkK[(size_t)(kp - ctx_len) * kv_dim + kvh * hd + d];
                            dot += (double)qp[d] * kv;
                        }
                        scores[kp] = dot * scale;
                        if (scores[kp] > mx) mx = scores[kp];
                    }
                    double sum = 0.0;
                    for (uint32_t kp = 0; kp < k_lim; kp++) { scores[kp] = exp(scores[kp] - mx); sum += scores[kp]; }
                    float *op = ref + ((size_t)r * nh + h) * hd;
                    for (uint32_t d = 0; d < hd; d++) {
                        double acc = 0.0;
                        for (uint32_t kp = 0; kp < k_lim; kp++) {
                            double vv = (kp < ctx_len)
                                ? (double)bf16_to_f32(KV[(size_t)kp * 2u * kv_dim + kv_dim + kvh * hd + d])
                                : (double)blkV[(size_t)(kp - ctx_len) * kv_dim + kvh * hd + d];
                            acc += scores[kp] * vv;
                        }
                        op[d] = (float)(acc / sum);
                    }
                }
            }
            free(scores);
            CHECK(glimmer_test_draft_attn_sk(tc, Q, KV, blkK, blkV, got, rows, ctx_len, nh, nkvh, hd, 0u, causal, 8u) == 0);
            double d = max_abs_diff_f32(ref, got, (size_t)rows * nh * hd);
            if (causal == 0) max_c0 = d; else max_c1 = d;
        }
        printf("  draft_attn_sk      max_abs_diff=%.2e / %.2e (causal=0 / causal=1)\n", max_c0, max_c1);
        CHECK(max_c0 < 3e-3 && max_c1 < 3e-3);
        free(Q); free(KV); free(blkK); free(blkV); free(ref); free(got);
    }

    glimmer_test_ctx_destroy(tc);
}

/* ============================================================================
 * 3. Synthetic End-to-End 4-Layer Glimmer + 5-Layer fractional_q4 DFlash-2 Test
 * ============================================================================ */

static void fill_rand_affine4(uint32_t *W, uint16_t *S, uint16_t *B, uint32_t N, uint32_t K, uint32_t gs, float scale_amp)
{
    uint32_t pcols = K / 8u, ngrp = K / gs;
    for (size_t i = 0; i < (size_t)N * pcols; i++) W[i] = next_u32();
    for (size_t i = 0; i < (size_t)N * ngrp; i++) {
        float s = next_f32(scale_amp);
        S[i] = f32_to_bf16(s);
        B[i] = f32_to_bf16(-7.5f * s + next_f32(0.002f));
    }
}

static void fill_rand_fq4(uint8_t *W, uint16_t *S, uint16_t *O, uint32_t N, uint32_t K, uint32_t gs, float scale_amp)
{
    uint32_t ngrp = K / gs;
    for (size_t i = 0; i < (size_t)N * (K / 2u); i++) W[i] = (uint8_t)(next_u32() & 0xFFu);
    for (size_t i = 0; i < (size_t)N * ngrp; i++) {
        S[i] = f32_to_f16(next_f32(scale_amp));
        O[i] = f32_to_f16(-7.5f);
    }
}

static void write_synth_tokenizer(const char *dir, uint32_t vocab)
{
    char tp[512], cp[512];
    snprintf(tp, sizeof(tp), "%s/tokenizer.json", dir);
    snprintf(cp, sizeof(cp), "%s/tokenizer_config.json", dir);
    FILE *f = fopen(tp, "wb");
    if (!f) return;
    fprintf(f, "{\"version\":\"1.0\",\"added_tokens\":["
               "{\"id\":60,\"content\":\"<|begin_of_text|>\",\"special\":true},"
               "{\"id\":61,\"content\":\"<|mask|>\",\"special\":true},"
               "{\"id\":62,\"content\":\"<|end_of_text|>\",\"special\":true},"
               "{\"id\":63,\"content\":\"<|eot|>\",\"special\":true}"
               "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
    /* Put a-z at 0..25, space/' '/digits/etc up to 59 */
    for (uint32_t i = 0; i < vocab - 4; i++) {
        unsigned ch = (i < 26) ? ('a' + i) : (i < 52 ? ('A' + (i - 26)) : ('0' + (i - 52)));
        fprintf(f, "%s\"%c\":%u", i ? "," : "", (char)ch, i);
    }
    fprintf(f, "},\"merges\":[]}}");
    fclose(f);

    FILE *fc = fopen(cp, "wb");
    if (fc) {
        fprintf(fc, "{\"bos_token_id\":60,\"eos_token_id\":[62,63]}");
        fclose(fc);
    }
}

typedef struct {
    int32_t *out;
    int      n;
} tok_collect_t;

static int collect_tok_cb(int32_t tid, const char *p, size_t pl, int ng, double el, void *u)
{
    (void)p; (void)pl; (void)ng; (void)el;
    tok_collect_t *c = (tok_collect_t *)u;
    if (c->n < 16) c->out[c->n++] = tid;
    return 0;
}

static void test_synthetic_end_to_end(void)
{
    char tdir[] = "/tmp/test_glimmer_m_XXXXXX";
    char ddir[] = "/tmp/test_glimmer_d_XXXXXX";
    if (!mkdtemp(tdir)) { CHECK(0); return; }
    if (!mkdtemp(ddir)) { rm_rf_tmp(tdir); CHECK(0); return; }

    const uint32_t H = 64, FF = 128, NH = 4, NKVH = 2, HD = 16, V = 64, GS = 32, NL = 4, SW = 4;
    const uint32_t Qw = NH * HD, KVw = NKVH * HD;

    write_synth_tokenizer(tdir, V);
    {
        char cp[512];
        snprintf(cp, sizeof(cp), "%s/config.json", tdir);
        FILE *f = fopen(cp, "wb");
        if (!f) { rm_rf_tmp(tdir); rm_rf_tmp(ddir); CHECK(0); return; }
        fprintf(f,
            "{\"architectures\":[\"MuseGlimmerForConditionalGeneration\"],"
            "\"model_type\":\"muse_glimmer\","
            "\"text_config\":{\"model_type\":\"muse_glimmer_text\","
            "\"hidden_size\":%u,\"intermediate_size\":%u,\"num_hidden_layers\":%u,"
            "\"num_attention_heads\":%u,\"num_key_value_heads\":%u,\"head_dim\":%u,"
            "\"vocab_size\":%u,\"sliding_window\":%u,\"max_position_embeddings\":512,"
            "\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,"
            "\"output_multiplier\":0.19611613513818404,\"final_logit_softcapping\":20.0,"
            "\"rope_parameters\":{\"rope_theta\":500000.0},"
            "\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],"
            "\"layer_rope_theta\":[500000.0,500000.0,500000.0,0],"
            "\"bos_token_id\":60,\"eos_token_id\":[62,63],\"tie_word_embeddings\":false},"
            "\"quantization\":{\"bits\":4,\"group_size\":%u,\"mode\":\"affine\"}}",
            H, FF, NL, NH, NKVH, HD, V, SW, GS);
        fclose(f);
    }

    /* Allocate & write synthetic target safetensors */
    st_write_entry_t *ents = calloc(256, sizeof(st_write_entry_t));
    void **ptrs = calloc(256, sizeof(void *));
    size_t ne = 0, np = 0;

    #define ADD_AFF4(NAME, R, C, AMP) do { \
        uint32_t *_w = malloc((size_t)(R) * ((C) / 8u) * 4u); \
        uint16_t *_s = malloc((size_t)(R) * ((C) / GS) * 2u); \
        uint16_t *_b = malloc((size_t)(R) * ((C) / GS) * 2u); \
        fill_rand_affine4(_w, _s, _b, (R), (C), GS, (AMP)); \
        ptrs[np++] = _w; ptrs[np++] = _s; ptrs[np++] = _b; \
        snprintf(ents[ne].name, 128, "%s.weight", (NAME)); \
        ents[ne].dtype = "U32"; ents[ne].ndim = 2; ents[ne].shape[0] = (R); ents[ne].shape[1] = (C) / 8u; \
        ents[ne].data = _w; ents[ne].nbytes = (size_t)(R) * ((C) / 8u) * 4u; ne++; \
        snprintf(ents[ne].name, 128, "%s.scales", (NAME)); \
        ents[ne].dtype = "BF16"; ents[ne].ndim = 2; ents[ne].shape[0] = (R); ents[ne].shape[1] = (C) / GS; \
        ents[ne].data = _s; ents[ne].nbytes = (size_t)(R) * ((C) / GS) * 2u; ne++; \
        snprintf(ents[ne].name, 128, "%s.biases", (NAME)); \
        ents[ne].dtype = "BF16"; ents[ne].ndim = 2; ents[ne].shape[0] = (R); ents[ne].shape[1] = (C) / GS; \
        ents[ne].data = _b; ents[ne].nbytes = (size_t)(R) * ((C) / GS) * 2u; ne++; \
    } while (0)

    #define ADD_BF16(NAME, D0, D1, ND, BIAS_V, AMP) do { \
        size_t _cnt = (size_t)(D0) * ((ND) >= 2 ? (size_t)(D1) : 1u); \
        uint16_t *_v = malloc(_cnt * 2u); \
        for (size_t _i = 0; _i < _cnt; _i++) _v[_i] = f32_to_bf16((BIAS_V) + next_f32((AMP))); \
        ptrs[np++] = _v; \
        snprintf(ents[ne].name, 128, "%s", (NAME)); \
        ents[ne].dtype = "BF16"; ents[ne].ndim = (ND); \
        ents[ne].shape[0] = (D0); ents[ne].shape[1] = (D1); \
        ents[ne].data = _v; ents[ne].nbytes = _cnt * 2u; ne++; \
    } while (0)

    ADD_AFF4("language_model.model.embed_tokens", V, H, 0.05f);
    ADD_AFF4("lm_head", V, H, 0.05f);
    ADD_BF16("language_model.model.norm.weight", H, 0, 1, 1.0f, 0.2f);

    for (uint32_t l = 0; l < NL; l++) {
        char bn[128];
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.input_layernorm.weight", l);
        ADD_BF16(bn, H, 0, 1, 0.0f, 0.2f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.post_attention_layernorm.weight", l);
        ADD_BF16(bn, H, 0, 1, 0.0f, 0.2f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.pre_feedforward_layernorm.weight", l);
        ADD_BF16(bn, H, 0, 1, 0.0f, 0.2f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.post_feedforward_layernorm.weight", l);
        ADD_BF16(bn, H, 0, 1, 0.0f, 0.2f);

        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.self_attn.q_proj", l);
        ADD_AFF4(bn, Qw, H, 0.03f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.self_attn.k_proj", l);
        ADD_AFF4(bn, KVw, H, 0.03f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.self_attn.v_proj", l);
        ADD_AFF4(bn, KVw, H, 0.03f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.self_attn.o_proj", l);
        ADD_AFF4(bn, H, Qw, 0.03f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.self_attn.gate_proj", l);
        ADD_AFF4(bn, Qw, H, 0.03f);

        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.mlp.gate_proj", l);
        ADD_AFF4(bn, FF, H, 0.03f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.mlp.up_proj", l);
        ADD_AFF4(bn, FF, H, 0.03f);
        snprintf(bn, sizeof(bn), "language_model.model.layers.%u.mlp.down_proj", l);
        ADD_AFF4(bn, H, FF, 0.03f);
    }

    char stp[512];
    snprintf(stp, sizeof(stp), "%s/model.safetensors", tdir);
    CHECK(write_safetensors_file_mod(stp, ents, ne, 1ULL) == 0);
    for (size_t i = 0; i < np; i++) free(ptrs[i]);

    /* Synthetic 5-layer fractional_q4 DFlash-2 draft */
    const uint32_t DL = 5, DGS = 32, SRANK = 64, CGS = 16;
    const uint32_t DYNW = 4u * (H / CGS);
    {
        char cp[512], pp[512];
        snprintf(cp, sizeof(cp), "%s/config.json", ddir);
        FILE *f = fopen(cp, "wb");
        if (!f) { free(ents); free(ptrs); rm_rf_tmp(tdir); rm_rf_tmp(ddir); CHECK(0); return; }
        fprintf(f,
            "{\"architectures\":[\"DFlash2DraftModel\"],\"hidden_size\":%u,"
            "\"intermediate_size\":%u,\"num_hidden_layers\":%u,"
            "\"num_attention_heads\":%u,\"num_key_value_heads\":%u,\"head_dim\":%u,"
            "\"vocab_size\":%u,\"rms_norm_eps\":1e-5,\"rope_parameters\":{\"rope_theta\":500000.0},"
            "\"is_causal\":false,\"sliding_window\":%u,\"eos_token_id\":[62,63],"
            "\"dflash_config\":{\"block_size\":8,\"mask_token_id\":61,\"target_layer_ids\":[0,1,2,3],"
            "\"conv_kernel_size\":2,\"conv_group_size\":%u,\"selector_rank\":%u,\"selector_top_k\":16},"
            "\"quantization_config\":{\"quant_method\":\"fractional_q4\",\"bits\":4,\"group_size\":%u}}",
            H, FF, DL, NH, NKVH, HD, V, SW, CGS, SRANK, DGS);
        fclose(f);

        snprintf(pp, sizeof(pp), "%s/packed_quant_config.json", ddir);
        FILE *pf = fopen(pp, "wb");
        if (!pf) { free(ents); free(ptrs); rm_rf_tmp(tdir); rm_rf_tmp(ddir); CHECK(0); return; }
        fprintf(pf, "{\"quant_method\":\"fractional_q4\",\"group_size\":%u}", DGS);
        fclose(pf);
    }

    ne = 0; np = 0;
    #define ADD_FQ4(NAME, R, C, AMP) do { \
        uint8_t *_w = malloc((size_t)(R) * ((C) / 2u)); \
        uint16_t *_s = malloc((size_t)(R) * ((C) / DGS) * 2u); \
        uint16_t *_o = malloc((size_t)(R) * ((C) / DGS) * 2u); \
        fill_rand_fq4(_w, _s, _o, (R), (C), DGS, (AMP)); \
        ptrs[np++] = _w; ptrs[np++] = _s; ptrs[np++] = _o; \
        snprintf(ents[ne].name, 128, "%s.weight_packed", (NAME)); \
        ents[ne].dtype = "U8"; ents[ne].ndim = 2; ents[ne].shape[0] = (R); ents[ne].shape[1] = (C) / 2u; \
        ents[ne].data = _w; ents[ne].nbytes = (size_t)(R) * ((C) / 2u); ne++; \
        snprintf(ents[ne].name, 128, "%s.weight_scale", (NAME)); \
        ents[ne].dtype = "F16"; ents[ne].ndim = 2; ents[ne].shape[0] = (R); ents[ne].shape[1] = (C) / DGS; \
        ents[ne].data = _s; ents[ne].nbytes = (size_t)(R) * ((C) / DGS) * 2u; ne++; \
        snprintf(ents[ne].name, 128, "%s.weight_offset", (NAME)); \
        ents[ne].dtype = "F16"; ents[ne].ndim = 2; ents[ne].shape[0] = (R); ents[ne].shape[1] = (C) / DGS; \
        ents[ne].data = _o; ents[ne].nbytes = (size_t)(R) * ((C) / DGS) * 2u; ne++; \
    } while (0)

    ADD_FQ4("fc", H, H * NL, 0.02f);
    ADD_BF16("hidden_norm.weight", H, 0, 1, 1.0f, 0.1f);
    ADD_BF16("norm.weight", H, 0, 1, 1.0f, 0.1f);
    ADD_BF16("candidate_selector.hidden_projection.weight", SRANK, H, 2, 0.0f, 0.05f);
    ADD_BF16("candidate_selector.predecessor_codebook", V, SRANK, 2, 0.0f, 0.05f);
    ADD_BF16("candidate_selector.successor_codebook", V, SRANK, 2, 0.0f, 0.05f);

    for (uint32_t l = 0; l < DL; l++) {
        char bn[128];
        snprintf(bn, sizeof(bn), "layers.%u.input_layernorm.weight", l);
        ADD_BF16(bn, H, 0, 1, 1.0f, 0.1f);
        snprintf(bn, sizeof(bn), "layers.%u.post_attention_layernorm.weight", l);
        ADD_BF16(bn, H, 0, 1, 1.0f, 0.1f);
        snprintf(bn, sizeof(bn), "layers.%u.self_attn.q_norm.weight", l);
        ADD_BF16(bn, HD, 0, 1, 1.0f, 0.1f);
        snprintf(bn, sizeof(bn), "layers.%u.self_attn.k_norm.weight", l);
        ADD_BF16(bn, HD, 0, 1, 1.0f, 0.1f);

        /* base_kernel [2, 2, H] -> write as 3D shape [2, 2, H] */
        uint16_t *abk = malloc(4u * H * 2u);
        for (size_t i = 0; i < 4u * H; i++) abk[i] = f32_to_bf16(0.5f + next_f32(0.1f));
        ptrs[np++] = abk;
        snprintf(ents[ne].name, 128, "layers.%u.attention_conv.base_kernel", l);
        ents[ne].dtype = "BF16"; ents[ne].ndim = 3;
        ents[ne].shape[0] = 2; ents[ne].shape[1] = 2; ents[ne].shape[2] = H;
        ents[ne].data = abk; ents[ne].nbytes = 4u * H * 2u; ne++;

        snprintf(bn, sizeof(bn), "layers.%u.attention_conv.kernel_projection.weight", l);
        ADD_BF16(bn, DYNW, H, 2, 0.0f, 0.05f);

        uint16_t *mbk = malloc(4u * H * 2u);
        for (size_t i = 0; i < 4u * H; i++) mbk[i] = f32_to_bf16(0.5f + next_f32(0.1f));
        ptrs[np++] = mbk;
        snprintf(ents[ne].name, 128, "layers.%u.mlp_conv.base_kernel", l);
        ents[ne].dtype = "BF16"; ents[ne].ndim = 3;
        ents[ne].shape[0] = 2; ents[ne].shape[1] = 2; ents[ne].shape[2] = H;
        ents[ne].data = mbk; ents[ne].nbytes = 4u * H * 2u; ne++;

        snprintf(bn, sizeof(bn), "layers.%u.mlp_conv.kernel_projection.weight", l);
        ADD_BF16(bn, DYNW, H, 2, 0.0f, 0.05f);

        snprintf(bn, sizeof(bn), "layers.%u.self_attn.q_proj", l);
        ADD_FQ4(bn, Qw, H, 0.03f);
        snprintf(bn, sizeof(bn), "layers.%u.self_attn.k_proj", l);
        ADD_FQ4(bn, KVw, H, 0.03f);
        snprintf(bn, sizeof(bn), "layers.%u.self_attn.v_proj", l);
        ADD_FQ4(bn, KVw, H, 0.03f);
        snprintf(bn, sizeof(bn), "layers.%u.self_attn.o_proj", l);
        ADD_FQ4(bn, H, Qw, 0.03f);
        snprintf(bn, sizeof(bn), "layers.%u.mlp.gate_proj", l);
        ADD_FQ4(bn, FF, H, 0.03f);
        snprintf(bn, sizeof(bn), "layers.%u.mlp.up_proj", l);
        ADD_FQ4(bn, FF, H, 0.03f);
        snprintf(bn, sizeof(bn), "layers.%u.mlp.down_proj", l);
        ADD_FQ4(bn, H, FF, 0.03f);
    }

    char dstp[512];
    snprintf(dstp, sizeof(dstp), "%s/model.safetensors", ddir);
    CHECK(write_safetensors_file(dstp, ents, ne) == 0);
    for (size_t i = 0; i < np; i++) free(ptrs[i]);
    free(ents);
    free(ptrs);

    CHECK(glimmer_is_model_dir(tdir) == 1);

    /* A. Pure greedy AR (no draft, n_draft=0) + radix prefix cache hit + logit bound + full-attn check */
    const int32_t prompt[8] = { 60, 0, 1, 2, 3, 4, 5, 6 };
    const int32_t prompt_t0[8] = { 59, 0, 1, 2, 3, 4, 5, 6 };
    int32_t ar_toks[16];
    int n_ar = 0;
    {
        glimmer_engine_t *eng = glimmer_engine_create(tdir, "src/metal/glimmer.metal", NULL, 128, 0);
        CHECK(eng != NULL);
        if (eng) {
            glimmer_gen_params_t gp = { 0.0f, 1.0f, 0, 10, 0 };
            glimmer_gen_stats_t gs1 = {0};
            tok_collect_t ctx1 = { ar_toks, 0 };
            CHECK(glimmer_engine_generate(eng, prompt, 8, &gp, collect_tok_cb, &ctx1, &gs1) == 0);
            n_ar = ctx1.n;
            CHECK(n_ar > 0 && gs1.cached_tokens == 0);

            /* Verify softcap |logit| <= 20.0 */
            uint32_t lv = 0;
            const float *logits = glimmer_engine_last_logits(eng, &lv);
            CHECK(logits != NULL && lv == V);
            float max_abs_l = 0.0f;
            if (logits) {
                for (uint32_t i = 0; i < lv; i++) {
                    CHECK(isfinite(logits[i]));
                    if (fabsf(logits[i]) > max_abs_l) max_abs_l = fabsf(logits[i]);
                }
                CHECK(max_abs_l <= 20.0f + 1e-5f);
            }

            /* Save first-step logits for prompt vs prompt_t0 (token 0 is outside sliding_window=4,
               so only layer 3 full unrotated attention can observe token 0!) */
            glimmer_gen_params_t gp1 = { 0.0f, 1.0f, 0, 1, 0 };
            int32_t tmp_t[2];
            tok_collect_t ctx_p1 = { tmp_t, 0 };
            CHECK(glimmer_engine_generate(eng, prompt, 8, &gp1, collect_tok_cb, &ctx_p1, NULL) == 0);
            float *l_a = malloc(V * sizeof(float));
            memcpy(l_a, glimmer_engine_last_logits(eng, NULL), V * sizeof(float));

            ctx_p1.n = 0;
            CHECK(glimmer_engine_generate(eng, prompt_t0, 8, &gp1, collect_tok_cb, &ctx_p1, NULL) == 0);
            double diff_t0 = max_abs_diff_f32(l_a, glimmer_engine_last_logits(eng, NULL), V);
            CHECK(diff_t0 > 1e-4);
            free(l_a);

            /* Repeat exact same prompt -> radix cache hit */
            int32_t cached_toks[16];
            tok_collect_t ctx2 = { cached_toks, 0 };
            glimmer_gen_stats_t gs2 = {0};
            CHECK(glimmer_engine_generate(eng, prompt, 8, &gp, collect_tok_cb, &ctx2, &gs2) == 0);
            CHECK(gs2.cached_tokens == 8);
            CHECK(ctx2.n == n_ar);
            for (int i = 0; i < n_ar; i++) CHECK(cached_toks[i] == ar_toks[i]);
            printf("[test] synthetic 4L Glimmer greedy AR (%d toks, max|logit|=%.3f, full-attn diff=%.3f) + radix hit (cached=%zu): ok\n",
                   n_ar, max_abs_l, diff_t0, gs2.cached_tokens);
            glimmer_engine_destroy(eng);
        }
    }

    /* B. DFlash-2 speculative decode lossless token-ID parity vs pure greedy AR */
    {
        glimmer_engine_t *eng = glimmer_engine_create(tdir, "src/metal/glimmer.metal", ddir, 128, 4);
        CHECK(eng != NULL);
        if (eng) {
            CHECK(glimmer_engine_has_draft(eng) == 1);
            int32_t spec_toks[16];
            tok_collect_t ctxs = { spec_toks, 0 };
            glimmer_gen_params_t gp = { 0.0f, 1.0f, 0, 10, 0 };
            glimmer_gen_stats_t gss = {0};
            CHECK(glimmer_engine_generate(eng, prompt, 8, &gp, collect_tok_cb, &ctxs, &gss) == 0);
            CHECK(ctxs.n == n_ar);
            for (int i = 0; i < n_ar; i++) CHECK(spec_toks[i] == ar_toks[i]);

            /* Also verify radix hit with DFlash-2 active */
            int32_t spec_toks2[16];
            tok_collect_t ctxs2 = { spec_toks2, 0 };
            glimmer_gen_stats_t gss2 = {0};
            CHECK(glimmer_engine_generate(eng, prompt, 8, &gp, collect_tok_cb, &ctxs2, &gss2) == 0);
            CHECK(gss2.cached_tokens == 8 && ctxs2.n == n_ar);
            for (int i = 0; i < n_ar; i++) CHECK(spec_toks2[i] == ar_toks[i]);

            printf("[test] synthetic DFlash-2 lossless parity (%d toks) + radix hit (cached=%zu): ok\n",
                   ctxs.n, gss2.cached_tokens);
            glimmer_engine_destroy(eng);
        }
    }

    /* C. ngram_sam fallback speculation (no --draft) lossless parity vs pure greedy AR */
    {
        glimmer_engine_t *eng_ar = glimmer_engine_create(tdir, "src/metal/glimmer.metal", NULL, 128, 0);
        glimmer_engine_t *eng_sam = glimmer_engine_create(tdir, "src/metal/glimmer.metal", NULL, 128, 4);
        CHECK(eng_ar != NULL && eng_sam != NULL);
        if (eng_ar && eng_sam) {
            const int32_t rep_prompt[10] = { 60, 1, 2, 3, 4, 1, 2, 3, 4, 1 };
            int32_t r_ar[16], r_sam[16];
            tok_collect_t ca = { r_ar, 0 }, cs = { r_sam, 0 };
            glimmer_gen_params_t gp = { 0.0f, 1.0f, 0, 10, 0 };
            glimmer_gen_stats_t ga = {0}, gs = {0};
            CHECK(glimmer_engine_generate(eng_ar, rep_prompt, 10, &gp, collect_tok_cb, &ca, &ga) == 0);
            CHECK(glimmer_engine_generate(eng_sam, rep_prompt, 10, &gp, collect_tok_cb, &cs, &gs) == 0);
            CHECK(ca.n > 0 && cs.n == ca.n);
            for (int i = 0; i < ca.n; i++) CHECK(r_sam[i] == r_ar[i]);
            printf("[test] synthetic ngram_sam lossless parity (%d toks): ok\n", cs.n);
        }
        glimmer_engine_destroy(eng_ar);
        glimmer_engine_destroy(eng_sam);
    }

    rm_rf_tmp(tdir);
    rm_rf_tmp(ddir);
}

static void ref_mg_tiled_q4(int is_gs64, uint32_t M, uint32_t N, uint32_t K,
                            uint32_t apply_softcap, float mult, float softcap,
                            const uint8_t *wp, const uint16_t *wso_f16,
                            const uint16_t *x_bf16, float *y_ref)
{
    uint32_t G = K >> 8u;
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t n = 0u; n < N; n++) {
            uint32_t nt = n >> 5u;
            uint32_t r = n & 31u;
            double acc = 0.0;
            for (uint32_t g = 0u; g < G; g++) {
                size_t tidx = (size_t)nt * G + g;
                const uint8_t *row_wp = wp + tidx * 4096u + (size_t)r * 128u;
                if (!is_gs64) {
                    size_t wso_i = (tidx * 32u + r) * 2u;
                    double sc = (double)f16_to_f32(wso_f16[wso_i]);
                    double of = (double)f16_to_f32(wso_f16[wso_i + 1u]);
                    for (uint32_t k = 0u; k < 256u; k++) {
                        uint8_t byte = row_wp[k >> 1u];
                        uint32_t nib = (k & 1u) ? (byte >> 4u) : (byte & 15u);
                        double wv = (double)nib * sc + of;
                        double xv = (double)bf16_to_f32(x_bf16[(size_t)m * K + (g << 8u) + k]);
                        acc += xv * wv;
                    }
                } else {
                    for (uint32_t sub = 0u; sub < 4u; sub++) {
                        size_t wso_i = (tidx * 128u + sub * 32u + r) * 2u;
                        double sc = (double)f16_to_f32(wso_f16[wso_i]);
                        double of = (double)f16_to_f32(wso_f16[wso_i + 1u]);
                        for (uint32_t k = 0u; k < 64u; k++) {
                            uint32_t kk = (sub << 6u) + k;
                            uint8_t byte = row_wp[kk >> 1u];
                            uint32_t nib = (kk & 1u) ? (byte >> 4u) : (byte & 15u);
                            double wv = (double)nib * sc + of;
                            double xv = (double)bf16_to_f32(x_bf16[(size_t)m * K + (g << 8u) + kk]);
                            acc += xv * wv;
                        }
                    }
                }
            }
            float v = (float)acc;
            if (apply_softcap) {
                double z = ((double)v * (double)mult) / (double)softcap;
                if (z > 20.0) z = 20.0;
                if (z < -20.0) z = -20.0;
                v = (float)((double)softcap * tanh(z));
            }
            y_ref[(size_t)m * N + n] = v;
        }
    }
}

static void fill_mg_tiled_q4(int is_gs64, uint32_t N, uint32_t K, uint8_t *wp, uint16_t *wso_f16)
{
    uint32_t G = K >> 8u;
    size_t nt = N >> 5u;
    size_t wp_bytes = nt * G * 4096u;
    size_t wso_pairs = nt * G * (is_gs64 ? 128u : 32u);
    for (size_t i = 0u; i < wp_bytes; i++) wp[i] = (uint8_t)(next_u32() & 0xFFu);
    for (size_t i = 0u; i < wso_pairs; i++) {
        float sc = next_f32(0.02f);
        float off = is_gs64 ? next_f32(0.1f) : (sc * (-7.5f + next_f32(0.25f)));
        wso_f16[i * 2u] = f32_to_f16(sc);
        wso_f16[i * 2u + 1u] = f32_to_f16(off);
    }
}

static void build_mg_xsum(uint32_t M, uint32_t K, uint32_t xsum_mode, const uint16_t *x_bf16, float *x_sum)
{
    uint32_t grp_sz = (xsum_mode == 2u) ? 32u : ((xsum_mode == 1u) ? 64u : 256u);
    uint32_t ngrp = K / grp_sz;
    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t g = 0u; g < ngrp; g++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < grp_sz; k++) {
                s += (double)bf16_to_f32(x_bf16[(size_t)m * K + g * grp_sz + k]);
            }
            x_sum[(size_t)m * ngrp + g] = (float)s;
        }
    }
}

static void test_mg_metal4_parity(void)
{
    glimmer_test_ctx_t *tc = glimmer_test_ctx_create("src/metal/glimmer.metal");
    CHECK(tc != NULL);
    if (!tc) return;

    uint32_t caps = glimmer_test_mg_metal4_caps(tc);
    printf("[test] Meta-FQ4 tiled kernel parity (Metal4 caps=0x%x):\n", caps);

    {
        uint32_t N = 160u, K = 2048u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, N, K, wp, wso);

        uint32_t ms[] = { 1u, 5u, 8u, 12u, 16u };
        uint32_t sks[] = { 1u, 2u, 4u, 8u };
        double max_m3 = 0.0, max_m4 = 0.0, max_m4_vs_m3 = 0.0;
        for (int mi = 0; mi < 5; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs0 = malloc((size_t)M * G * sizeof(float));
            float *xs1 = malloc((size_t)M * (K >> 6u) * sizeof(float));
            float *xs2 = malloc((size_t)M * (K >> 5u) * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs0);
            build_mg_xsum(M, K, 1u, x, xs1);
            build_mg_xsum(M, K, 2u, x, xs2);
            float *yref = calloc((size_t)M * N, sizeof(float));
            float *ym3 = calloc((size_t)M * N, sizeof(float));
            float *ym4 = calloc((size_t)M * N, sizeof(float));

            for (uint32_t sc = 0u; sc <= 1u; sc++) {
                float mult = 1.0f, cap = 30.0f;
                ref_mg_tiled_q4(0, M, N, K, sc, mult, cap, wp, wso, x, yref);
                for (int si = 0; si < 4; si++) {
                    uint32_t sk = sks[si];
                    uint32_t max_xm = (M == 1u) ? 0u : 2u;
                    for (uint32_t xm = 0u; xm <= max_xm; xm++) {
                        const float *xs = (xm == 2u) ? xs2 : ((xm == 1u) ? xs1 : xs0);
                        CHECK(glimmer_test_mg_q4_single(tc, 0, 0, M, N, K, xm, sk, sc, mult, cap, wp, wso, x, xs, ym3) == 0);
                        double dm3 = max_abs_diff_f32(yref, ym3, (size_t)M * N);
                        if (dm3 > max_m3) max_m3 = dm3;

                        int need_bit = (M == 1u) ? 4 : 2;
                        if (caps & (uint32_t)need_bit) {
                            CHECK(glimmer_test_mg_q4_single(tc, 1, 0, M, N, K, xm, sk, sc, mult, cap, wp, wso, x, xs, ym4) == 0);
                            double dm4 = max_abs_diff_f32(yref, ym4, (size_t)M * N);
                            double d34 = max_abs_diff_f32(ym3, ym4, (size_t)M * N);
                            if (dm4 > max_m4) max_m4 = dm4;
                            if (d34 > max_m4_vs_m3) max_m4_vs_m3 = d34;
                            if (M >= 2u) {
                                CHECK(glimmer_test_mg_q4_single(tc, 2, 0, M, N, K, xm, sk, sc, mult, cap, wp, wso, x, xs, ym4) == 0);
                                double dm4s = max_abs_diff_f32(yref, ym4, (size_t)M * N);
                                double d34s = max_abs_diff_f32(ym3, ym4, (size_t)M * N);
                                if (dm4s > max_m4) max_m4 = dm4s;
                                if (d34s > max_m4_vs_m3) max_m4_vs_m3 = d34s;
                            }
                        }
                    }
                }
            }
            free(x); free(xs0); free(xs1); free(xs2); free(yref); free(ym3); free(ym4);
        }
        printf("  mg_dec_g256        ref_m3=%.2e ref_m4=%.2e m4_vs_m3=%.2e (M=1/5/8/12/16, N=160, SK=1/2/4/8, xsum=0/1/2, sc=0/1)\n",
               max_m3, max_m4, max_m4_vs_m3);
        CHECK(max_m3 < 2e-4 && max_m4 < 2e-4 && max_m4_vs_m3 < 2e-4);
        free(wp); free(wso);
    }

    {
        uint32_t N = 128u, K = 1024u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(N >> 5u) * G * 128u * 4u);
        fill_mg_tiled_q4(1, N, K, wp, wso);
        uint32_t ms[] = { 5u, 8u, 12u, 16u };
        double max_m3 = 0.0, max_m4 = 0.0;
        for (int mi = 0; mi < 4; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs1 = malloc((size_t)M * (K >> 6u) * sizeof(float));
            float *xs2 = malloc((size_t)M * (K >> 5u) * sizeof(float));
            build_mg_xsum(M, K, 1u, x, xs1);
            build_mg_xsum(M, K, 2u, x, xs2);
            float *yref = calloc((size_t)M * N, sizeof(float));
            float *ym3 = calloc((size_t)M * N, sizeof(float));
            float *ym4 = calloc((size_t)M * N, sizeof(float));
            ref_mg_tiled_q4(1, M, N, K, 0u, 1.0f, 30.0f, wp, wso, x, yref);
            for (int xm_i = 0; xm_i < 2; xm_i++) {
                uint32_t xm = xm_i ? 2u : 0u;
                const float *xs = xm_i ? xs2 : xs1;
                for (uint32_t sk = 1u; sk <= 4u; sk *= 4u) {
                    CHECK(glimmer_test_mg_q4_single(tc, 0, 1, M, N, K, xm, sk, 0u, 1.0f, 30.0f, wp, wso, x, xs, ym3) == 0);
                    double dm3 = max_abs_diff_f32(yref, ym3, (size_t)M * N);
                    if (dm3 > max_m3) max_m3 = dm3;
                    if (caps & 2u) {
                        CHECK(glimmer_test_mg_q4_single(tc, 1, 1, M, N, K, xm, sk, 0u, 1.0f, 30.0f, wp, wso, x, xs, ym4) == 0);
                        double dm4 = max_abs_diff_f32(yref, ym4, (size_t)M * N);
                        if (dm4 > max_m4) max_m4 = dm4;
                    }
                }
            }
            free(x); free(xs1); free(xs2); free(yref); free(ym3); free(ym4);
        }
        printf("  mg_dec_gs64        ref_m3=%.2e ref_m4=%.2e (M=5/8/12/16, SK=1/4, xsum=0/2)\n", max_m3, max_m4);
        CHECK(max_m3 < 2e-4 && max_m4 < 2e-4);
        free(wp); free(wso);
    }

    {
        uint32_t K = 1024u, G = K >> 8u;
        uint32_t Ns[4] = { 128u, 64u, 64u, 128u };
        uint8_t *wps[4];
        uint16_t *wsos[4];
        for (int p = 0; p < 4; p++) {
            wps[p] = malloc((size_t)(Ns[p] >> 5u) * G * 4096u);
            wsos[p] = malloc((size_t)(Ns[p] >> 5u) * G * 32u * 4u);
            fill_mg_tiled_q4(0, Ns[p], K, wps[p], wsos[p]);
        }
        uint32_t ms[] = { 1u, 5u, 8u, 12u, 16u, 25u, 82u, 130u };
        double max_dec = 0.0, max_pf = 0.0;
        for (int mi = 0; mi < 8; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs = malloc((size_t)M * G * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs);
            float *yref[4], *ym3[4], *ym4[4];
            for (int p = 0; p < 4; p++) {
                yref[p] = calloc((size_t)M * Ns[p], sizeof(float));
                ym3[p] = calloc((size_t)M * Ns[p], sizeof(float));
                ym4[p] = calloc((size_t)M * Ns[p], sizeof(float));
                ref_mg_tiled_q4(0, M, Ns[p], K, 0u, 1.0f, 30.0f, wps[p], wsos[p], x, yref[p]);
            }
            CHECK(glimmer_test_mg_q4_multi(tc, 0, M, K, 4u, Ns, 4u, (const uint8_t *const *)wps, (const uint16_t *const *)wsos, x, xs, ym3) == 0);
            for (int p = 0; p < 4; p++) {
                double d = max_abs_diff_f32(yref[p], ym3[p], (size_t)M * Ns[p]);
                CHECK(d < 2e-4);
            }
            if (M <= 16u) {
                uint32_t need = (M == 1u) ? 4u : 2u;
                if (caps & need) {
                    for (uint32_t sk = 1u; sk <= 4u; sk *= 4u) {
                        CHECK(glimmer_test_mg_q4_multi(tc, 1, M, K, 4u, Ns, sk, (const uint8_t *const *)wps, (const uint16_t *const *)wsos, x, xs, ym4) == 0);
                        for (int p = 0; p < 4; p++) {
                            double d = max_abs_diff_f32(yref[p], ym4[p], (size_t)M * Ns[p]);
                            if (d > max_dec) max_dec = d;
                        }
                    }
                }
            } else if (caps & 1u) {
                for (uint32_t mode = 0u; mode <= 3u; mode++) {
                    CHECK(glimmer_test_mg_q4_multi(tc, 2, M, K, 4u, Ns, mode, (const uint8_t *const *)wps, (const uint16_t *const *)wsos, x, xs, ym4) == 0);
                    for (int p = 0; p < 4; p++) {
                        double d = max_abs_diff_f32(yref[p], ym4[p], (size_t)M * Ns[p]);
                        if (d > max_pf) max_pf = d;
                    }
                }
            }
            free(x); free(xs);
            for (int p = 0; p < 4; p++) { free(yref[p]); free(ym3[p]); free(ym4[p]); }
        }
        printf("  mg_multi_g256      m4_dec=%.2e m4_pf=%.2e (M=1/5/8/12/16/25/82/130, 4-proj)\n", max_dec, max_pf);
        CHECK(max_dec < 2e-4 && max_pf < 2e-3);
        for (int p = 0; p < 4; p++) { free(wps[p]); free(wsos[p]); }
    }

    {
        uint32_t N = 160u, K = 1024u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, N, K, wp, wso);
        uint32_t ms[] = { 25u, 37u, 82u, 130u };
        double max_dir = 0.0, max_stg = 0.0;
        for (int mi = 0; mi < 4; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs = malloc((size_t)M * G * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs);
            float *yref = calloc((size_t)M * N, sizeof(float));
            float *ym4 = calloc((size_t)M * N, sizeof(float));
            ref_mg_tiled_q4(0, M, N, K, 0u, 1.0f, 30.0f, wp, wso, x, yref);
            if (caps & 1u) {
                for (uint32_t m64 = 0u; m64 <= 1u; m64++) {
                    CHECK(glimmer_test_mg_q4_single(tc, 3, 0, M, N, K, 0u, m64, 0u, 1.0f, 30.0f, wp, wso, x, xs, ym4) == 0);
                    double d = max_abs_diff_f32(yref, ym4, (size_t)M * N);
                    if (d > max_dir) max_dir = d;
                }
                for (uint32_t sm = 0u; sm <= 2u; sm++) {
                    CHECK(glimmer_test_mg_q4_single(tc, 4, 0, M, N, K, 0u, sm, 0u, 1.0f, 30.0f, wp, wso, x, xs, ym4) == 0);
                    double d = max_abs_diff_f32(yref, ym4, (size_t)M * N);
                    if (d > max_stg) max_stg = d;
                }
            }
            free(x); free(xs); free(yref); free(ym4);
        }
        printf("  mg_pf_single_g256  m4_dir=%.2e m4_staged=%.2e (M=25/37/82/130, N=160 tail)\n", max_dir, max_stg);
        CHECK(max_dir < 2e-4 && max_stg < 2e-3);
        free(wp); free(wso);
    }

    {
        uint32_t N = 128u, K = 1024u, G = K >> 8u;
        uint8_t *wpg = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wsog = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        uint8_t *wpu = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wsou = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, N, K, wpg, wsog);
        fill_mg_tiled_q4(0, N, K, wpu, wsou);
        uint32_t ms[] = { 1u, 5u, 8u, 12u, 16u, 25u, 82u, 130u };
        double max_dec = 0.0, max_xs = 0.0, max_pf = 0.0;
        for (int mi = 0; mi < 8; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs = malloc((size_t)M * G * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs);
            float *yg = calloc((size_t)M * N, sizeof(float));
            float *yu = calloc((size_t)M * N, sizeof(float));
            ref_mg_tiled_q4(0, M, N, K, 0u, 1.0f, 30.0f, wpg, wsog, x, yg);
            ref_mg_tiled_q4(0, M, N, K, 0u, 1.0f, 30.0f, wpu, wsou, x, yu);
            float *oref = malloc((size_t)M * N * sizeof(float));
            for (size_t i = 0u; i < (size_t)M * N; i++) {
                double g = yg[i], u = yu[i];
                oref[i] = bf16_to_f32(f32_to_bf16((float)((g / (1.0 + exp(-g))) * u)));
            }
            uint16_t *ob = malloc((size_t)M * N * 2u);
            float *xso = calloc((size_t)M * (N >> 5u), sizeof(float));
            if (M <= 16u) {
                uint32_t need = (M == 1u) ? 4u : 2u;
                if (caps & need) {
                    CHECK(glimmer_test_mg_q4_gu(tc, 1, M, N, K, wpg, wsog, wpu, wsou, x, xs, ob, xso) == 0);
                    for (size_t i = 0u; i < (size_t)M * N; i++) {
                        double d = fabs((double)oref[i] - (double)bf16_to_f32(ob[i]));
                        if (d > max_dec) max_dec = d;
                    }
                    if (M >= 2u) {
                        for (uint32_t m = 0u; m < M; m++) {
                            for (uint32_t nt = 0u; nt < (N >> 5u); nt++) {
                                double s = 0.0;
                                for (uint32_t c = 0u; c < 32u; c++) s += (double)bf16_to_f32(ob[(size_t)m * N + nt * 32u + c]);
                                double d = fabs(s - (double)xso[(size_t)m * (N >> 5u) + nt]);
                                if (d > max_xs) max_xs = d;
                            }
                        }
                    }
                }
            } else if (caps & 1u) {
                for (int ik = 2; ik <= 4; ik++) {
                    CHECK(glimmer_test_mg_q4_gu(tc, ik, M, N, K, wpg, wsog, wpu, wsou, x, xs, ob, NULL) == 0);
                    for (size_t i = 0u; i < (size_t)M * N; i++) {
                        double d = fabs((double)oref[i] - (double)bf16_to_f32(ob[i]));
                        if (d > max_pf) max_pf = d;
                    }
                }
            }
            free(x); free(xs); free(yg); free(yu); free(oref); free(ob); free(xso);
        }
        printf("  mg_gu_swiglu_g256  m4_dec=%.2e m4_xsum=%.2e m4_pf=%.2e\n", max_dec, max_xs, max_pf);
        CHECK(max_dec < 2e-2 && max_xs < 1e-4 && max_pf < 3e-2);
        free(wpg); free(wsog); free(wpu); free(wsou);
    }

    if (caps & 8u) {
        uint32_t M = 37u;
        float *Q = malloc((size_t)M * 4096u * sizeof(float));
        float *Gate = malloc((size_t)M * 4096u * sizeof(float));
        uint16_t *Kc = malloc((size_t)4096u * 256u * 2u);
        uint16_t *Vc = malloc((size_t)4096u * 256u * 2u);
        uint16_t *O3 = malloc((size_t)M * 4096u * 2u);
        uint16_t *O4 = malloc((size_t)M * 4096u * 2u);
        float *Xs3 = malloc((size_t)M * 16u * sizeof(float));
        float *Xs4 = malloc((size_t)M * 16u * sizeof(float));
        for (size_t i = 0u; i < (size_t)M * 4096u; i++) { Q[i] = next_f32(1.0f); Gate[i] = next_f32(2.0f); }
        for (size_t i = 0u; i < (size_t)4096u * 256u; i++) { Kc[i] = f32_to_bf16(next_f32(0.5f)); Vc[i] = f32_to_bf16(next_f32(0.5f)); }
        double max_o = 0.0, max_x = 0.0;
        for (uint32_t sl = 0u; sl <= 1u; sl++) {
            uint32_t bp = sl ? 2040u : 0u;
            CHECK(glimmer_test_mg_attn_prefill(tc, 0, M, bp, sl, Q, Kc, Vc, Gate, O3, Xs3) == 0);
            CHECK(glimmer_test_mg_attn_prefill(tc, 1, M, bp, sl, Q, Kc, Vc, Gate, O4, Xs4) == 0);
            for (size_t i = 0u; i < (size_t)M * 4096u; i++) {
                double d = fabs((double)bf16_to_f32(O3[i]) - (double)bf16_to_f32(O4[i]));
                if (d > max_o) max_o = d;
            }
            for (size_t i = 0u; i < (size_t)M * 16u; i++) {
                double d = fabs((double)Xs3[i] - (double)Xs4[i]);
                if (d > max_x) max_x = d;
            }
        }
        printf("  mg_m4_attn_pf      errO=%.2e errXs=%.2e (M=37, sl=0/1, base_pos=0/2040)\n", max_o, max_x);
        CHECK(max_o < 5e-3 && max_x < 5e-2);
        free(Q); free(Gate); free(Kc); free(Vc); free(O3); free(O4); free(Xs3); free(Xs4);
    }

    if (caps & 16u) {
        uint32_t N = 160u, K = 2048u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, N, K, wp, wso);
        uint32_t ms[] = { 5u, 8u, 12u, 16u };
        double max_s = 0.0, max_m = 0.0, max_gu = 0.0, max_gux = 0.0;
        for (int mi = 0; mi < 4; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs0 = malloc((size_t)M * G * sizeof(float));
            float *xs1 = malloc((size_t)M * (K >> 6u) * sizeof(float));
            float *xs2 = malloc((size_t)M * (K >> 5u) * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs0);
            build_mg_xsum(M, K, 1u, x, xs1);
            build_mg_xsum(M, K, 2u, x, xs2);
            float *yref = calloc((size_t)M * N, sizeof(float));
            float *ygot = calloc((size_t)M * N, sizeof(float));
            for (uint32_t sc = 0u; sc <= 1u; sc++) {
                ref_mg_tiled_q4(0, M, N, K, sc, 1.0f, 30.0f, wp, wso, x, yref);
                for (uint32_t xm = 0u; xm <= 2u; xm++) {
                    const float *xs = (xm == 2u) ? xs2 : ((xm == 1u) ? xs1 : xs0);
                    CHECK(glimmer_test_mg_q4_single(tc, 8, 0, M, N, K, xm, 1u, sc, 1.0f, 30.0f, wp, wso, x, xs, ygot) == 0);
                    double d0 = max_abs_diff_f32(yref, ygot, (size_t)M * N);
                    if (d0 > max_s) max_s = d0;
                    CHECK(glimmer_test_mg_q4_single(tc, 9, 0, M, N, K, xm, 1u, sc, 1.0f, 30.0f, wp, wso, x, xs, ygot) == 0);
                    double d1 = max_abs_diff_f32(yref, ygot, (size_t)M * N);
                    if (d1 > max_s) max_s = d1;
                }
            }
            free(x); free(xs0); free(xs1); free(xs2); free(yref); free(ygot);
        }
        free(wp); free(wso);

        uint32_t Ns[4] = { 128u, 64u, 64u, 128u };
        uint8_t *wps[4];
        uint16_t *wsos[4];
        for (int p = 0; p < 4; p++) {
            wps[p] = malloc((size_t)(Ns[p] >> 5u) * G * 4096u);
            wsos[p] = malloc((size_t)(Ns[p] >> 5u) * G * 32u * 4u);
            fill_mg_tiled_q4(0, Ns[p], K, wps[p], wsos[p]);
        }
        for (int mi = 0; mi < 4; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs = malloc((size_t)M * G * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs);
            float *yref[4], *ygot[4];
            for (int p = 0; p < 4; p++) {
                yref[p] = calloc((size_t)M * Ns[p], sizeof(float));
                ygot[p] = calloc((size_t)M * Ns[p], sizeof(float));
                ref_mg_tiled_q4(0, M, Ns[p], K, 0u, 1.0f, 30.0f, wps[p], wsos[p], x, yref[p]);
            }
            for (uint32_t ks = 4u; ks <= 8u; ks += 4u) {
                if (M <= 8u && ks == 8u) continue;
                CHECK(glimmer_test_mg_q4_multi(tc, 6, M, K, 4u, Ns, ks, (const uint8_t *const *)wps, (const uint16_t *const *)wsos, x, xs, ygot) == 0);
                for (int p = 0; p < 4; p++) {
                    double d = max_abs_diff_f32(yref[p], ygot[p], (size_t)M * Ns[p]);
                    if (d > max_m) max_m = d;
                }
            }
            free(x); free(xs);
            for (int p = 0; p < 4; p++) { free(yref[p]); free(ygot[p]); }
        }
        for (int p = 0; p < 4; p++) { free(wps[p]); free(wsos[p]); }

        uint32_t gN = 128u;
        uint8_t *wpg = malloc((size_t)(gN >> 5u) * G * 4096u);
        uint16_t *wsog = malloc((size_t)(gN >> 5u) * G * 32u * 4u);
        uint8_t *wpu = malloc((size_t)(gN >> 5u) * G * 4096u);
        uint16_t *wsou = malloc((size_t)(gN >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, gN, K, wpg, wsog);
        fill_mg_tiled_q4(0, gN, K, wpu, wsou);
        for (int mi = 0; mi < 4; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs = malloc((size_t)M * G * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs);
            float *yg = calloc((size_t)M * gN, sizeof(float));
            float *yu = calloc((size_t)M * gN, sizeof(float));
            ref_mg_tiled_q4(0, M, gN, K, 0u, 1.0f, 30.0f, wpg, wsog, x, yg);
            ref_mg_tiled_q4(0, M, gN, K, 0u, 1.0f, 30.0f, wpu, wsou, x, yu);
            uint16_t *ob = malloc((size_t)M * gN * 2u);
            float *xso = calloc((size_t)M * (gN >> 5u), sizeof(float));
            CHECK(glimmer_test_mg_q4_gu(tc, 8, M, gN, K, wpg, wsog, wpu, wsou, x, xs, ob, xso) == 0);
            for (size_t i = 0u; i < (size_t)M * gN; i++) {
                double g = yg[i], u = yu[i];
                double rf = (double)bf16_to_f32(f32_to_bf16((float)((g / (1.0 + exp(-g))) * u)));
                double d = fabs(rf - (double)bf16_to_f32(ob[i]));
                if (d > max_gu) max_gu = d;
            }
            for (uint32_t m = 0u; m < M; m++) {
                for (uint32_t nt = 0u; nt < (gN >> 5u); nt++) {
                    double s = 0.0;
                    for (uint32_t c = 0u; c < 32u; c++) s += (double)bf16_to_f32(ob[(size_t)m * gN + nt * 32u + c]);
                    double d = fabs(s - (double)xso[(size_t)m * (gN >> 5u) + nt]);
                    if (d > max_gux) max_gux = d;
                }
            }
            free(x); free(xs); free(yg); free(yu); free(ob); free(xso);
        }
        free(wpg); free(wsog); free(wpu); free(wsou);
        printf("  mg_m4_nosal_dec    single=%.2e multi=%.2e gu=%.2e gu_xsum=%.2e (M=5/8/12/16, N=160, xsum=0/1/2, sc=0/1)\n",
               max_s, max_m, max_gu, max_gux);
        CHECK(max_s < 2e-4 && max_m < 2e-4 && max_gu < 2e-2 && max_gux < 1e-4);
    }

    {
        uint32_t N = 160u, K = 2048u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, N, K, wp, wso);
        uint16_t *x = malloc((size_t)8u * K * 2u);
        for (size_t i = 0u; i < (size_t)8u * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
        float *xs = malloc((size_t)8u * G * sizeof(float));
        build_mg_xsum(8u, K, 0u, x, xs);
        float *yref = calloc((size_t)8u * N, sizeof(float));
        float *ygot = calloc((size_t)8u * N, sizeof(float));
        ref_mg_tiled_q4(0, 8u, N, K, 0u, 1.0f, 30.0f, wp, wso, x, yref);
        double max_n32 = 0.0;
        uint32_t sks[3] = { 1u, 4u, 8u };
        for (int si = 0; si < 3; si++) {
            CHECK(glimmer_test_mg_q4_single(tc, 5, 0, 8u, N, K, 0u, sks[si], 0u, 1.0f, 30.0f, wp, wso, x, xs, ygot) == 0);
            double d = max_abs_diff_f32(yref, ygot, (size_t)8u * N);
            if (d > max_n32) max_n32 = d;
        }
        uint32_t Ns[4] = { 128u, 64u, 64u, 128u };
        uint8_t *wps[4]; uint16_t *wsos[4]; float *mref[4]; float *mgot[4];
        double max_mn32 = 0.0;
        for (int p = 0; p < 4; p++) {
            wps[p] = malloc((size_t)(Ns[p] >> 5u) * G * 4096u);
            wsos[p] = malloc((size_t)(Ns[p] >> 5u) * G * 32u * 4u);
            fill_mg_tiled_q4(0, Ns[p], K, wps[p], wsos[p]);
            mref[p] = calloc((size_t)8u * Ns[p], sizeof(float));
            mgot[p] = calloc((size_t)8u * Ns[p], sizeof(float));
            ref_mg_tiled_q4(0, 8u, Ns[p], K, 0u, 1.0f, 30.0f, wps[p], wsos[p], x, mref[p]);
        }
        CHECK(glimmer_test_mg_q4_multi(tc, 3, 8u, K, 4u, Ns, 4u, (const uint8_t *const *)wps, (const uint16_t *const *)wsos, x, xs, mgot) == 0);
        for (int p = 0; p < 4; p++) {
            double d = max_abs_diff_f32(mref[p], mgot[p], (size_t)8u * Ns[p]);
            if (d > max_mn32) max_mn32 = d;
            free(wps[p]); free(wsos[p]); free(mref[p]); free(mgot[p]);
        }
        uint32_t gN = 128u, gK = 4096u, gG = gK >> 8u;
        uint8_t *wpg = malloc((size_t)(gN >> 5u) * gG * 4096u);
        uint16_t *wsog = malloc((size_t)(gN >> 5u) * gG * 32u * 4u);
        uint8_t *wpu = malloc((size_t)(gN >> 5u) * gG * 4096u);
        uint16_t *wsou = malloc((size_t)(gN >> 5u) * gG * 32u * 4u);
        fill_mg_tiled_q4(0, gN, gK, wpg, wsog);
        fill_mg_tiled_q4(0, gN, gK, wpu, wsou);
        uint16_t *xg = malloc((size_t)16u * gK * 2u);
        for (size_t i = 0u; i < (size_t)16u * gK; i++) xg[i] = f32_to_bf16(next_f32(0.5f));
        float *xsg = malloc((size_t)16u * gG * sizeof(float));
        build_mg_xsum(16u, gK, 0u, xg, xsg);
        float *yg = calloc((size_t)16u * gN, sizeof(float));
        float *yu = calloc((size_t)16u * gN, sizeof(float));
        ref_mg_tiled_q4(0, 16u, gN, gK, 0u, 1.0f, 30.0f, wpg, wsog, xg, yg);
        ref_mg_tiled_q4(0, 16u, gN, gK, 0u, 1.0f, 30.0f, wpu, wsou, xg, yu);
        uint16_t *ob16 = malloc((size_t)16u * gN * 2u);
        float *xso16 = calloc((size_t)16u * (gN >> 5u), sizeof(float));
        CHECK(glimmer_test_mg_q4_gu(tc, 5, 16u, gN, gK, wpg, wsog, wpu, wsou, xg, xsg, ob16, xso16) == 0);
        double max_gu16 = 0.0;
        for (size_t i = 0u; i < (size_t)16u * gN; i++) {
            double g = yg[i], u = yu[i];
            float oref = bf16_to_f32(f32_to_bf16((float)((g / (1.0 + exp(-g))) * u)));
            double d = fabs((double)oref - (double)bf16_to_f32(ob16[i]));
            if (d > max_gu16) max_gu16 = d;
        }
        printf("  candC_opt_kernels  n32=%.2e multi_n32=%.2e gu_m16_ks4=%.2e\n", max_n32, max_mn32, max_gu16);
        CHECK(max_n32 < 2e-4 && max_mn32 < 2e-4 && max_gu16 < 2e-2);
        free(wp); free(wso); free(x); free(xs); free(yref); free(ygot);
        free(wpg); free(wsog); free(wpu); free(wsou); free(xg); free(xsg); free(yg); free(yu); free(ob16); free(xso16);
    }

    {
        uint32_t N = 256u, K = 4096u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        uint8_t *wp2 = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso2 = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, N, K, wp, wso);
        fill_mg_tiled_q4(0, N, K, wp2, wso2);
        uint16_t *x = malloc((size_t)K * 2u);
        for (uint32_t i = 0u; i < K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
        float *yref = calloc(N, sizeof(float));
        float *ygot = calloc(N, sizeof(float));
        ref_mg_tiled_q4(0, 1u, N, K, 0u, 1.0f, 30.0f, wp, wso, x, yref);
        CHECK(glimmer_test_mg_q4_single(tc, 6, 0, 1u, N, K, 0u, 1u, 0u, 1.0f, 30.0f, wp, wso, x, NULL, ygot) == 0);
        double max_s = max_abs_diff_f32(yref, ygot, N);

        uint32_t Ns[4] = { 128u, 64u, 64u, 128u };
        uint8_t *wps[4]; uint16_t *wsos[4]; float *mref[4]; float *mgot[4];
        for (int p = 0; p < 4; p++) {
            wps[p] = malloc((size_t)(Ns[p] >> 5u) * G * 4096u);
            wsos[p] = malloc((size_t)(Ns[p] >> 5u) * G * 32u * 4u);
            fill_mg_tiled_q4(0, Ns[p], K, wps[p], wsos[p]);
            mref[p] = calloc(Ns[p], sizeof(float));
            mgot[p] = calloc(Ns[p], sizeof(float));
            ref_mg_tiled_q4(0, 1u, Ns[p], K, 0u, 1.0f, 30.0f, wps[p], wsos[p], x, mref[p]);
        }
        CHECK(glimmer_test_mg_q4_multi(tc, 4, 1u, K, 4u, Ns, 1u, (const uint8_t *const *)wps, (const uint16_t *const *)wsos, x, NULL, mgot) == 0);
        double max_m = 0.0;
        for (int p = 0; p < 4; p++) {
            double d = max_abs_diff_f32(mref[p], mgot[p], Ns[p]);
            if (d > max_m) max_m = d;
            free(wps[p]); free(wsos[p]); free(mref[p]); free(mgot[p]);
        }

        float *yg = calloc(N, sizeof(float));
        float *yu = calloc(N, sizeof(float));
        ref_mg_tiled_q4(0, 1u, N, K, 0u, 1.0f, 30.0f, wp, wso, x, yg);
        ref_mg_tiled_q4(0, 1u, N, K, 0u, 1.0f, 30.0f, wp2, wso2, x, yu);
        uint16_t *ob = malloc((size_t)N * 2u);
        CHECK(glimmer_test_mg_q4_gu(tc, 6, 1u, N, K, wp, wso, wp2, wso2, x, NULL, ob, NULL) == 0);
        double max_gu = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double g = yg[i], u = yu[i];
            float oref = bf16_to_f32(f32_to_bf16((float)((g / (1.0 + exp(-g))) * u)));
            double d = fabs((double)oref - (double)bf16_to_f32(ob[i]));
            if (d > max_gu) max_gu = d;
        }
        printf("  m1_nosal_kernels   single=%.2e multi=%.2e gu=%.2e (N=%u K=%u)\n", max_s, max_m, max_gu, N, K);
        CHECK(max_s < 2e-4 && max_m < 2e-4 && max_gu < 2e-2);
        free(wp); free(wso); free(wp2); free(wso2); free(x); free(yref); free(ygot); free(yg); free(yu); free(ob);
    }

    {
        uint32_t ms[4] = { 5u, 8u, 12u, 16u };
        uint32_t N = 256u, K = 6656u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        uint8_t *wp2 = malloc((size_t)(N >> 5u) * G * 4096u);
        uint16_t *wso2 = malloc((size_t)(N >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, N, K, wp, wso);
        fill_mg_tiled_q4(0, N, K, wp2, wso2);
        uint32_t dN = 128u, dK = 256u, dG = dK >> 8u;
        uint8_t *wpd = malloc((size_t)(dN >> 5u) * dG * 4096u);
        uint16_t *wsod = malloc((size_t)(dN >> 5u) * dG * 32u * 4u);
        fill_mg_tiled_q4(0, dN, dK, wpd, wsod);
        uint32_t Ns[4] = { 128u, 64u, 64u, 128u };
        uint8_t *wps[4]; uint16_t *wsos[4];
        for (int p = 0; p < 4; p++) {
            wps[p] = malloc((size_t)(Ns[p] >> 5u) * G * 4096u);
            wsos[p] = malloc((size_t)(Ns[p] >> 5u) * G * 32u * 4u);
            fill_mg_tiled_q4(0, Ns[p], K, wps[p], wsos[p]);
        }
        double max_s = 0.0, max_m = 0.0, max_gu = 0.0, max_chain = 0.0;
        for (int mi = 0; mi < 4; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs = malloc((size_t)M * G * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs);
            float *yref = calloc((size_t)M * N, sizeof(float));
            float *ygot = calloc((size_t)M * N, sizeof(float));
            ref_mg_tiled_q4(0, M, N, K, 0u, 1.0f, 30.0f, wp, wso, x, yref);
            CHECK(glimmer_test_mg_q4_single(tc, 7, 0, M, N, K, 0u, 1u, 0u, 1.0f, 30.0f, wp, wso, x, xs, ygot) == 0);
            double ds = max_abs_diff_f32(yref, ygot, (size_t)M * N);
            if (ds > max_s) max_s = ds;

            float *mref[4], *mgot[4];
            for (int p = 0; p < 4; p++) {
                mref[p] = calloc((size_t)M * Ns[p], sizeof(float));
                mgot[p] = calloc((size_t)M * Ns[p], sizeof(float));
                ref_mg_tiled_q4(0, M, Ns[p], K, 0u, 1.0f, 30.0f, wps[p], wsos[p], x, mref[p]);
            }
            CHECK(glimmer_test_mg_q4_multi(tc, 5, M, K, 4u, Ns, 1u, (const uint8_t *const *)wps, (const uint16_t *const *)wsos, x, xs, mgot) == 0);
            for (int p = 0; p < 4; p++) {
                double dm = max_abs_diff_f32(mref[p], mgot[p], (size_t)M * Ns[p]);
                if (dm > max_m) max_m = dm;
                free(mref[p]); free(mgot[p]);
            }

            float *yg = calloc((size_t)M * N, sizeof(float));
            float *yu = calloc((size_t)M * N, sizeof(float));
            ref_mg_tiled_q4(0, M, N, K, 0u, 1.0f, 30.0f, wp, wso, x, yg);
            ref_mg_tiled_q4(0, M, N, K, 0u, 1.0f, 30.0f, wp2, wso2, x, yu);
            uint16_t *ob = malloc((size_t)M * N * 2u);
            float *xso16 = calloc((size_t)M * (N >> 4u), sizeof(float));
            CHECK(glimmer_test_mg_q4_gu(tc, 7, M, N, K, wp, wso, wp2, wso2, x, xs, ob, xso16) == 0);
            for (size_t i = 0u; i < (size_t)M * N; i++) {
                double g = yg[i], u = yu[i];
                float oref = bf16_to_f32(f32_to_bf16((float)((g / (1.0 + exp(-g))) * u)));
                double dg = fabs((double)oref - (double)bf16_to_f32(ob[i]));
                if (dg > max_gu) max_gu = dg;
            }
            float *dref = calloc((size_t)M * dN, sizeof(float));
            float *dgot = calloc((size_t)M * dN, sizeof(float));
            ref_mg_tiled_q4(0, M, dN, dK, 0u, 1.0f, 30.0f, wpd, wsod, ob, dref);
            CHECK(glimmer_test_mg_q4_single(tc, 7, 0, M, dN, dK, 3u, 1u, 0u, 1.0f, 30.0f, wpd, wsod, ob, xso16, dgot) == 0);
            double dc = max_abs_diff_f32(dref, dgot, (size_t)M * dN);
            if (dc > max_chain) max_chain = dc;
            free(x); free(xs); free(yref); free(ygot); free(yg); free(yu); free(ob); free(xso16); free(dref); free(dgot);
        }
        printf("  candC_c16_ks4      single=%.2e multi=%.2e gu=%.2e gu_dn_xsum16=%.2e (M=5/8/12/16, K=6656)\n",
               max_s, max_m, max_gu, max_chain);
        CHECK(max_s < 2e-4 && max_m < 2e-4 && max_gu < 2e-2 && max_chain < 2e-4);
        for (int p = 0; p < 4; p++) { free(wps[p]); free(wsos[p]); }
        free(wp); free(wso); free(wp2); free(wso2); free(wpd); free(wsod);
    }

    {
        uint32_t V = 1024u, K = 1024u, G = K >> 8u;
        uint8_t *wp = malloc((size_t)(V >> 5u) * G * 4096u);
        uint16_t *wso = malloc((size_t)(V >> 5u) * G * 32u * 4u);
        fill_mg_tiled_q4(0, V, K, wp, wso);
        uint32_t ms[3] = { 1u, 8u, 16u };
        int mismatches = 0;
        for (int mi = 0; mi < 3; mi++) {
            uint32_t M = ms[mi];
            uint16_t *x = malloc((size_t)M * K * 2u);
            for (size_t i = 0u; i < (size_t)M * K; i++) x[i] = f32_to_bf16(next_f32(0.5f));
            float *xs = malloc((size_t)M * G * sizeof(float));
            build_mg_xsum(M, K, 0u, x, xs);
            float *yref = calloc((size_t)M * V, sizeof(float));
            ref_mg_tiled_q4(0, M, V, K, 1u, 0.2f, 20.0f, wp, wso, x, yref);
            uint32_t ref_arg[16], got3[16], got4[16];
            for (uint32_t m = 0u; m < M; m++) {
                float best = -1e30f; uint32_t bi = 0u;
                for (uint32_t v = 0u; v < V; v++) {
                    if (yref[(size_t)m * V + v] > best) { best = yref[(size_t)m * V + v]; bi = v; }
                }
                ref_arg[m] = bi;
            }
            CHECK(glimmer_test_mg_lm_argmax(tc, 0, M, V, K, 0.2f, 20.0f, wp, wso, x, xs, got3) == 0);
            for (uint32_t m = 0u; m < M; m++) if (got3[m] != ref_arg[m]) mismatches++;
            uint32_t need = (M == 1u) ? 4u : 2u;
            if (caps & need) {
                CHECK(glimmer_test_mg_lm_argmax(tc, 1, M, V, K, 0.2f, 20.0f, wp, wso, x, xs, got4) == 0);
                for (uint32_t m = 0u; m < M; m++) if (got4[m] != ref_arg[m]) mismatches++;
            }
            free(x); free(xs); free(yref);
        }
        printf("  mg_fused_argmax    mismatches=%d (M=1/8/16, V=1024, M3+M4)\n", mismatches);
        CHECK(mismatches == 0);
        free(wp); free(wso);
    }

    {
        uint32_t ms[4] = { 5u, 8u, 12u, 16u };
        uint32_t bps[2] = { 39u, 127u };
        double max_bf = 0.0, max_q4_8r = 0.0, max_q4_vs_bf = 0.0;
        for (int bi = 0; bi < 2; bi++) {
            uint32_t bp = bps[bi];
            for (int mi = 0; mi < 4; mi++) {
                uint32_t M = ms[mi];
                uint32_t tot_kv = bp + M;
                float *Q = malloc((size_t)M * 4096u * sizeof(float));
                float *Gate = malloc((size_t)M * 4096u * sizeof(float));
                float *Kin = malloc((size_t)tot_kv * 256u * sizeof(float));
                float *Vin = malloc((size_t)tot_kv * 256u * sizeof(float));
                uint16_t *Oref = malloc((size_t)M * 4096u * 2u);
                uint16_t *O8r = malloc((size_t)M * 4096u * 2u);
                uint16_t *Oq4 = malloc((size_t)M * 4096u * 2u);
                uint16_t *Oq4_8r = malloc((size_t)M * 4096u * 2u);
                for (size_t i = 0u; i < (size_t)M * 4096u; i++) { Q[i] = next_f32(0.8f); Gate[i] = next_f32(2.0f); }
                for (size_t i = 0u; i < (size_t)tot_kv * 256u; i++) { Kin[i] = next_f32(1.0f); Vin[i] = next_f32(0.5f); }
                uint32_t pos_b[16], msk_b[16];
                for (uint32_t m = 0u; m < M; m++) {
                    pos_b[m] = bp + (m < 4u ? m : (m - 3u));
                    msk_b[m] = (m == 0u) ? 1u : (1u | (1u << m));
                }
                for (uint32_t tm = 0u; tm <= 1u; tm++) {
                    const uint32_t *pb = tm ? pos_b : NULL;
                    const uint32_t *mb = tm ? msk_b : NULL;
                    CHECK(glimmer_test_mg_attn_8row(tc, 0, 0u, M, bp, 0u, tm, pb, mb, Q, Kin, Vin, Gate, Oref, NULL) == 0);
                    CHECK(glimmer_test_mg_attn_8row(tc, 1, 0u, M, bp, 0u, tm, pb, mb, Q, Kin, Vin, Gate, O8r, NULL) == 0);
                    CHECK(glimmer_test_mg_attn_8row(tc, 0, 1u, M, bp, 0u, tm, pb, mb, Q, Kin, Vin, Gate, Oq4, NULL) == 0);
                    CHECK(glimmer_test_mg_attn_8row(tc, 1, 1u, M, bp, 0u, tm, pb, mb, Q, Kin, Vin, Gate, Oq4_8r, NULL) == 0);
                    for (size_t i = 0u; i < (size_t)M * 4096u; i++) {
                        double d1 = fabs((double)bf16_to_f32(Oref[i]) - (double)bf16_to_f32(O8r[i]));
                        double d2 = fabs((double)bf16_to_f32(Oq4[i]) - (double)bf16_to_f32(Oq4_8r[i]));
                        double d3 = fabs((double)bf16_to_f32(Oref[i]) - (double)bf16_to_f32(Oq4[i]));
                        if (d1 > max_bf) max_bf = d1;
                        if (d2 > max_q4_8r) max_q4_8r = d2;
                        if (d3 > max_q4_vs_bf) max_q4_vs_bf = d3;
                    }
                    CHECK(glimmer_test_mg_attn_8row(tc, 2, 0u, M, bp, 0u, tm, pb, mb, Q, Kin, Vin, Gate, O8r, NULL) == 0);
                    CHECK(glimmer_test_mg_attn_8row(tc, 2, 1u, M, bp, 0u, tm, pb, mb, Q, Kin, Vin, Gate, Oq4_8r, NULL) == 0);
                    for (size_t i = 0u; i < (size_t)M * 4096u; i++) {
                        double d1 = fabs((double)bf16_to_f32(Oref[i]) - (double)bf16_to_f32(O8r[i]));
                        double d2 = fabs((double)bf16_to_f32(Oq4[i]) - (double)bf16_to_f32(Oq4_8r[i]));
                        if (d1 > max_bf) max_bf = d1;
                        if (d2 > max_q4_8r) max_q4_8r = d2;
                    }
                }
                free(Q); free(Gate); free(Kin); free(Vin); free(Oref); free(O8r); free(Oq4); free(Oq4_8r);
            }
        }
        printf("  cand_attn_8row_q4  bf_8r=%.2e q4_8r=%.2e q4_vs_bf=%.2e (M=5/8/12/16, bp=39/127, causal+tree)\n",
               max_bf, max_q4_8r, max_q4_vs_bf);
        CHECK(max_bf < 5e-3 && max_q4_8r < 5e-3 && max_q4_vs_bf < 8e-2);
    }

    {
        uint32_t nAct = 8u;
        uint32_t pos[8] = { 17u, 39u, 63u, 85u, 111u, 128u, 155u, 191u };
        uint32_t maxp = 191u;
        float *Q = malloc((size_t)nAct * 4096u * sizeof(float));
        float *Gate = malloc((size_t)nAct * 4096u * sizeof(float));
        float *Kh = malloc((size_t)(maxp + 1u) * 256u * sizeof(float));
        float *Vh = malloc((size_t)(maxp + 1u) * 256u * sizeof(float));
        uint16_t *Oref = malloc((size_t)nAct * 4096u * 2u);
        uint16_t *Obat = malloc((size_t)nAct * 4096u * 2u);
        float *Xref = malloc((size_t)nAct * 16u * sizeof(float));
        float *Xbat = malloc((size_t)nAct * 16u * sizeof(float));
        for (size_t i = 0u; i < (size_t)nAct * 4096u; i++) { Q[i] = next_f32(0.8f); Gate[i] = next_f32(2.0f); }
        for (size_t i = 0u; i < (size_t)(maxp + 1u) * 256u; i++) { Kh[i] = next_f32(1.0f); Vh[i] = next_f32(0.5f); }
        double max_bf = 0.0, max_q4 = 0.0, max_xs = 0.0;
        for (uint32_t iq = 0u; iq <= 1u; iq++) {
            CHECK(glimmer_test_mg_attn_batch_m1(tc, 0, iq, nAct, pos, 0u, Q, Kh, Vh, Gate, Oref, Xref) == 0);
            CHECK(glimmer_test_mg_attn_batch_m1(tc, 1, iq, nAct, pos, 0u, Q, Kh, Vh, Gate, Obat, Xbat) == 0);
            for (size_t i = 0u; i < (size_t)nAct * 4096u; i++) {
                double d = fabs((double)bf16_to_f32(Oref[i]) - (double)bf16_to_f32(Obat[i]));
                if (iq == 0u) { if (d > max_bf) max_bf = d; } else { if (d > max_q4) max_q4 = d; }
            }
            for (size_t i = 0u; i < (size_t)nAct * 16u; i++) {
                double d = fabs((double)Xref[i] - (double)Xbat[i]);
                if (d > max_xs) max_xs = d;
            }
        }
        printf("  cand_attn_batch8u  bf_err=%.2e q4_err=%.2e xs_err=%.2e (8 slots, pos=17..191)\n",
               max_bf, max_q4, max_xs);
        CHECK(max_bf < 2e-3 && max_q4 < 2e-3 && max_xs < 2e-2);

        double max_m1_bf = 0.0, max_m1_q4 = 0.0;
        uint32_t m1_pos = 127u;
        for (uint32_t sl = 0u; sl <= 1u; sl++) {
            for (uint32_t iq = 0u; iq <= 1u; iq++) {
                CHECK(glimmer_test_mg_attn_batch_m1(tc, 0, iq, 1u, &m1_pos, sl, Q, Kh, Vh, Gate, Oref, NULL) == 0);
                CHECK(glimmer_test_mg_attn_batch_m1(tc, 2, iq, 1u, &m1_pos, sl, Q, Kh, Vh, Gate, Obat, NULL) == 0);
                for (size_t i = 0u; i < 4096u; i++) {
                    double d = fabs((double)bf16_to_f32(Oref[i]) - (double)bf16_to_f32(Obat[i]));
                    if (iq == 0u) { if (d > max_m1_bf) max_m1_bf = d; } else { if (d > max_m1_q4) max_m1_q4 = d; }
                }
            }
        }
        printf("  cand_attn_m1_32tg  bf_err=%.2e q4_err=%.2e (pos=%u, sl=0/1)\n", max_m1_bf, max_m1_q4, m1_pos);
        CHECK(max_m1_bf < 2e-3 && max_m1_q4 < 2e-3);
        free(Q); free(Gate); free(Kh); free(Vh); free(Oref); free(Obat); free(Xref); free(Xbat);
    }

    glimmer_test_ctx_destroy(tc);
}

#endif /* AI_HAS_METAL */

int main(void)
{
    test_safetensors_extended();
    test_hf_tokenizer_synthetic_and_real();
#ifdef AI_HAS_METAL
    printf("[test] Metal kernel parity vs double-precision C reference:\n");
    test_metal_kernel_parity();
    test_mg_metal4_parity();
    test_synthetic_end_to_end();
#else
    printf("[test] PORTABLE/non-Metal build: skipping Metal GPU tests\n");
#endif
    printf("test_glimmer: %s (%d failures)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures);
    return g_failures != 0;
}
