#define _POSIX_C_SOURCE 200809L
#include "tinyasr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_near(const char *name, double got, double want, double tol)
{
    if (fabs(got - want) > tol) {
        fprintf(stderr, "FAIL %s: got=%.8f want=%.8f diff=%.8e tol=%.8e\n",
                name, got, want, fabs(got - want), tol);
        return 1;
    }
    return 0;
}

static int test_f16_roundtrip(void)
{
    int fail = 0;
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, -12.5f, 0.0009765625f, 1024.0f};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
        uint16_t h = tasr_f32_to_f16(vals[i]);
        float r = tasr_f16_to_f32(h);
        fail |= check_near("f16_roundtrip", r, vals[i], 1e-3);
    }
    return fail;
}

static int test_fbank_exact(void)
{
    int fail = 0;
    tasr_fbank_t fb;
    tasr_fbank_init(&fb);
    if (tasr_fbank_num_frames(16000u) != 100u) return 1;
    if (tasr_fbank_num_frames(0u) != 0u) return 1;
    if (tasr_fbank_num_ready(279u) != 0u) return 1;
    if (tasr_fbank_num_ready(280u) != 1u) return 1;

    size_t n = 16000u;
    float *pcm = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        pcm[i] = 0.5f * sinf(2.0f * 3.14159265358979323846f * 440.0f * (float)i / 16000.0f);
    }
    size_t nf = tasr_fbank_num_frames(n);
    float *feats = malloc(nf * TASR_FBANK_BINS * sizeof(float));
    tasr_fbank_compute(&fb, pcm, n, 0u, nf, feats);

    for (size_t i = 0; i < nf * TASR_FBANK_BINS; i++) {
        if (!isfinite(feats[i])) {
            fprintf(stderr, "FAIL fbank non-finite at %zu\n", i);
            fail = 1;
            break;
        }
    }
    uint32_t peak_bin = 0;
    float peak_v = -1e30f;
    for (uint32_t b = 0; b < TASR_FBANK_BINS; b++) {
        float v = feats[50u * TASR_FBANK_BINS + b];
        if (v > peak_v) { peak_v = v; peak_bin = b; }
    }
    if (peak_bin < 10u || peak_bin > 22u) {
        fprintf(stderr, "FAIL fbank 440Hz peak bin=%u (expected 10..22)\n", peak_bin);
        fail = 1;
    }

    float *silence = calloc(n, sizeof(float));
    tasr_fbank_compute(&fb, silence, n, 0u, 10u, feats);
    fail |= check_near("fbank_silence", feats[0], logf(1.1920929e-7f), 1e-4);

    free(silence);
    free(feats);
    free(pcm);
    tasr_fbank_free(&fb);
    return fail;
}

static int test_tzf_reject_corrupt(void)
{
    tasr_tzf_t tzf;
    if (tasr_tzf_open_mem((const uint8_t *)"", 0u, &tzf) == 0) return 1;
    if (tasr_tzf_open_mem((const uint8_t *)"TZF7", 4u, &tzf) == 0) return 1;
    if (tasr_tzf_open_mem((const uint8_t *)"NOTATZF12345", 12u, &tzf) == 0) return 1;
    uint8_t trunc[16] = {'T', 'Z', 'F', '7', 5, 0, 0, 0, 10, 0, 'a', 'b', 'c', 0, 0, 0};
    if (tasr_tzf_open_mem(trunc, sizeof(trunc), &tzf) == 0) return 1;
    return 0;
}

static int test_text_and_wer(void)
{
    int fail = 0;
    double wer = 0.0, cer = 0.0;
    uint32_t we = 0, wr = 0, ce = 0, cr = 0;
    tasr_eval_wer_cer("Hello, world!", "hello world", &wer, &cer, &we, &wr, &ce, &cr);
    fail |= check_near("wer_exact", wer, 0.0, 1e-9);
    fail |= check_near("cer_exact", cer, 0.0, 1e-9);
    if (we != 0u || wr != 2u || ce != 0u) fail = 1;

    tasr_eval_wer_cer("the quick brown fox", "the fast brown fox", &wer, &cer, &we, &wr, &ce, &cr);
    fail |= check_near("wer_1of4", wer, 0.25, 1e-9);
    if (we != 1u || wr != 4u) fail = 1;

    tasr_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_langs = 1u;
    snprintf(cfg.langs[0].code, sizeof(cfg.langs[0].code), "en");
    cfg.langs[0].full_stop = '.';

    char *pieces[5] = {"<blk>", "\xe2\x96\x81Hello", ",", "\xe2\x96\x81world", "."};
    tasr_token_t toks[4] = {
        {1u, 10u, -0.1f},
        {2u, 12u, -0.1f},
        {3u, 20u, -0.1f},
        {4u, 22u, -0.1f}
    };
    tasr_word_t *ws = NULL;
    uint32_t nw = 0;
    tasr_tokens_to_words(&cfg, pieces, 5u, 0u, toks, 4u, NULL, 0u, 0.0, 1, &ws, &nw);
    if (nw != 2u) { fprintf(stderr, "FAIL words count=%u want 2\n", nw); return 1; }
    char *joined = tasr_words_join(ws, nw);
    if (!joined || strcmp(joined, "Hello, world.") != 0) {
        fprintf(stderr, "FAIL joined='%s' want 'Hello, world.'\n", joined ? joined : "");
        fail = 1;
    }
    free(joined);
    tasr_words_free(ws, nw);
    return fail;
}

static int test_real_model(const char *model_path, const char *wav_path)
{
    if (!model_path) model_path = getenv("TASR_TEST_MODEL");
    if (!model_path) return 0;

    tasr_tzf_t tzf;
    if (tasr_tzf_open(model_path, &tzf) != 0) {
        fprintf(stderr, "FAIL tasr_tzf_open(%s)\n", model_path);
        return 1;
    }
    tasr_config_t cfg;
    if (tasr_tzf_parse_config(&tzf, &cfg) != 0) {
        fprintf(stderr, "FAIL tasr_tzf_parse_config\n");
        tasr_tzf_close(&tzf);
        return 1;
    }
    if (cfg.n_stacks == 0u || cfg.n_langs == 0u || cfg.enc_dim == 0u) {
        fprintf(stderr, "FAIL invalid parsed config\n");
        tasr_config_free(&cfg);
        tasr_tzf_close(&tzf);
        return 1;
    }
    printf("  model=%s arch=%s stacks=%u enc_dim=%u langs=%u vocab=%u tdt=%d lstm=%d eou=%d\n",
           model_path, cfg.arch == TASR_ARCH_ZAPFORMER ? "zapformer" : "zipformer2",
           cfg.n_stacks, cfg.enc_dim, cfg.n_langs, cfg.vocab, cfg.has_tdt, cfg.has_lstm, cfg.has_eou);
    tasr_config_free(&cfg);
    tasr_tzf_close(&tzf);

    if (!wav_path) wav_path = getenv("TASR_TEST_WAV");
    if (!wav_path) return 0;

    float *pcm = NULL;
    size_t n_samp = 0;
    uint32_t sr = 0;
    if (tasr_wav_load(wav_path, &pcm, &n_samp, &sr) != 0) {
        fprintf(stderr, "FAIL tasr_wav_load(%s)\n", wav_path);
        return 1;
    }

#ifdef AI_HAS_METAL
    tasr_cpu_model_t *cm = tasr_cpu_open(model_path, NULL);
    if (!cm) { free(pcm); return 1; }
    float *enc_c = NULL;
    uint32_t te_c = 0;
    tasr_cpu_encode_audio(cm, pcm, n_samp, 0u, &enc_c, &te_c, NULL);

    int fail = 0;
    for (int mode = 0; mode <= 1; mode++) {
        tasr_engine_opts_t opt;
        tasr_engine_opts_defaults(&opt);
        opt.weight_mode = (mode == 0) ? TASR_W_FP16 : TASR_W_Q4;
        tasr_engine_t *eng = tasr_engine_open(model_path, NULL, &opt);
        if (!eng) { fail = 1; continue; }
        float *enc_m = NULL;
        uint32_t te_m = 0;
        tasr_engine_encode_audio(eng, pcm, n_samp, 0u, &enc_m, &te_m, NULL);
        if (te_m != te_c || te_m == 0u) {
            fprintf(stderr, "FAIL te mismatch mode=%d: metal=%u cpu=%u\n", mode, te_m, te_c);
            fail = 1;
        } else {
            double cos_v = tasr_cosine_f32(enc_m, enc_c, (size_t)te_m * tasr_cpu_config(cm)->enc_dim);
            float max_d = tasr_max_abs_f32(enc_m, enc_c, (size_t)te_m * tasr_cpu_config(cm)->enc_dim);
            printf("  metal(%s, m4=%d) vs cpu: te=%u cosine=%.6f max_abs=%.5f\n",
                   mode == 0 ? "fp16" : "q4", tasr_engine_metal4_active(eng), te_m, cos_v, max_d);
            if (cos_v < 0.999) {
                fprintf(stderr, "FAIL metal encoder parity cosine=%.6f < 0.999\n", cos_v);
                fail = 1;
            }
        }
        free(enc_m);
        tasr_engine_close(eng);
    }
    free(enc_c);
    tasr_cpu_close(cm);
    free(pcm);
    return fail;
#else
    free(pcm);
    return 0;
#endif
}

int main(int argc, char **argv)
{
    int fail = 0;
    const char *model_path = (argc >= 2) ? argv[1] : NULL;
    const char *wav_path = (argc >= 3) ? argv[2] : NULL;
    fail |= test_f16_roundtrip();
    fail |= test_fbank_exact();
    fail |= test_tzf_reject_corrupt();
    fail |= test_text_and_wer();
    fail |= test_real_model(model_path, wav_path);
    if (fail) {
        fprintf(stderr, "test_tinyasr: FAILED\n");
        return 1;
    }
    printf("test_tinyasr: ALL PASSED\n");
    return 0;
}
