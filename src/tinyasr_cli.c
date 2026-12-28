#define _POSIX_C_SOURCE 200809L
#include "tinyasr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef AI_HAS_METAL
static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
#endif

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s <model.tzf[.gz]> --lang <code> [options] <audio.wav>\n"
        "  --lang <code>            Language code (required, e.g. en, ru, uk, ja)\n"
        "  --vad <silero.onnx[.gz]> Enable full VAD + EOU chunked file pipeline\n"
        "  --mode <fp16|q4|auto>    Weight precision mode (default: auto -> q4)\n"
        "  --metal4 <auto|on|off>   Metal 4 MPP matmul2d mode (default: auto)\n"
        "  --decode <auto|amx|i8>   Decoder matmul backend (default: auto)\n"
        "  --beam <n>               Beam width (default: 4; 1 = greedy)\n"
        "  --cpu                    Run pure C11 CPU reference engine\n"
        "  --no-residency           Disable MTLResidencySet\n"
        "  --profile                Per-stage timing breakdown\n"
        "  --bench <n>              Run N timed trials after warmup\n"
        "  --warmup <n>             Warmup iterations for --bench (default: 3)\n"
        "  --bench-kernels          Run standalone Metal kernel microbenchmarks\n"
        "  --verify-cpu             Compare Metal encoder output and transcript vs C11 CPU\n"
        "  --ref-text <text>        Compute WER and CER against reference string\n"
        "  --dump-enc <path.bin>    Dump encoder float32 output to binary file\n"
        "  --json                   Emit machine-readable JSON output\n",
        prog);
}

static void print_json_escaped(const char *s)
{
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; p && *p; p++) {
        if (*p == '"') fputs("\\\"", stdout);
        else if (*p == '\\') fputs("\\\\", stdout);
        else if (*p == '\n') fputs("\\n", stdout);
        else if (*p == '\r') fputs("\\r", stdout);
        else if (*p == '\t') fputs("\\t", stdout);
        else putchar(*p);
    }
    putchar('"');
}

int main(int argc, char **argv)
{
    if (argc < 2) { usage(argv[0]); return 1; }
    const char *model_path = NULL;
    const char *audio_path = NULL;
    const char *vad_path = NULL;
    const char *lang = NULL;
    const char *ref_text = NULL;
    const char *dump_enc = NULL;
    tasr_engine_opts_t opt;
    tasr_engine_opts_defaults(&opt);
    uint32_t beam = 4u;
    int force_cpu = 0;
    int bench_n = 0;
    int warmup_n = 3;
    int bench_kernels = 0;
    int verify_cpu = 0;
    int as_json = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) lang = argv[++i];
        else if (strcmp(argv[i], "--vad") == 0 && i + 1 < argc) vad_path = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "fp16") == 0) opt.weight_mode = TASR_W_FP16;
            else if (strcmp(v, "q4") == 0) opt.weight_mode = TASR_W_Q4;
            else if (strcmp(v, "auto") == 0) opt.weight_mode = TASR_W_AUTO;
            else { fprintf(stderr, "tinyasr: unknown --mode %s\n", v); return 1; }
        } else if (strcmp(argv[i], "--metal4") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "auto") == 0) opt.metal4_mode = TASR_M4_AUTO;
            else if (strcmp(v, "on") == 0) opt.metal4_mode = TASR_M4_ON;
            else if (strcmp(v, "off") == 0) opt.metal4_mode = TASR_M4_OFF;
            else { fprintf(stderr, "tinyasr: unknown --metal4 %s\n", v); return 1; }
        } else if (strcmp(argv[i], "--decode") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "auto") == 0) opt.dec_mode = TASR_DEC_AUTO;
            else if (strcmp(v, "amx") == 0) opt.dec_mode = TASR_DEC_AMX;
            else if (strcmp(v, "i8") == 0) opt.dec_mode = TASR_DEC_I8;
            else { fprintf(stderr, "tinyasr: unknown --decode %s\n", v); return 1; }
        } else if (strcmp(argv[i], "--beam") == 0 && i + 1 < argc) beam = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--cpu") == 0) force_cpu = 1;
        else if (strcmp(argv[i], "--no-residency") == 0) opt.use_residency = 0;
        else if (strcmp(argv[i], "--profile") == 0) opt.profile_stages = 1;
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench-kernels") == 0) bench_kernels = 1;
        else if (strcmp(argv[i], "--verify-cpu") == 0) verify_cpu = 1;
        else if (strcmp(argv[i], "--ref-text") == 0 && i + 1 < argc) ref_text = argv[++i];
        else if (strcmp(argv[i], "--dump-enc") == 0 && i + 1 < argc) dump_enc = argv[++i];
        else if (strcmp(argv[i], "--json") == 0) as_json = 1;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
        else if (!model_path) model_path = argv[i];
        else if (!audio_path) audio_path = argv[i];
        else { fprintf(stderr, "tinyasr: unexpected argument %s\n", argv[i]); return 1; }
    }

    if (!model_path) { usage(argv[0]); return 1; }

#ifdef AI_HAS_METAL
    if (bench_kernels && !force_cpu) {
        tasr_engine_t *eng = tasr_engine_open(model_path, vad_path, &opt);
        if (!eng) { fprintf(stderr, "tinyasr: failed to open Metal engine\n"); return 1; }
        int rc = tasr_engine_bench_kernels(eng);
        tasr_engine_close(eng);
        return rc;
    }
#else
    (void)bench_kernels;
    (void)ref_text;
    (void)dump_enc;
    (void)force_cpu;
    (void)bench_n;
    (void)warmup_n;
    (void)verify_cpu;
#endif

    if (!audio_path || !lang) {
        fprintf(stderr, "tinyasr: --lang and <audio.wav> are required\n");
        return 1;
    }

    float *pcm = NULL;
    size_t n_samples = 0;
    uint32_t sr = 0;
    if (tasr_wav_load(audio_path, &pcm, &n_samples, &sr) != 0) {
        fprintf(stderr, "tinyasr: failed to load wav %s\n", audio_path);
        return 1;
    }
    if (sr != TASR_SAMPLE_RATE) {
        fprintf(stderr, "tinyasr: warning: wav sample rate is %u Hz (expected 16000 Hz)\n", sr);
    }

#ifdef AI_HAS_METAL
    if (!force_cpu) {
        tasr_engine_t *eng = tasr_engine_open(model_path, vad_path, &opt);
        if (!eng) { free(pcm); fprintf(stderr, "tinyasr: Metal engine open failed\n"); return 1; }
        const tasr_config_t *cfg = tasr_engine_config(eng);
        int li = tasr_find_lang(cfg, lang);
        if (li < 0) {
            fprintf(stderr, "tinyasr: language '%s' not supported by model\n", lang);
            tasr_engine_close(eng); free(pcm); return 1;
        }

        if (dump_enc) {
            float *enc = NULL;
            uint32_t te = 0;
            if (tasr_engine_encode_audio(eng, pcm, n_samples, (uint32_t)li, &enc, &te, NULL) == 0 && enc) {
                FILE *fp = fopen(dump_enc, "wb");
                if (fp) {
                    fwrite(enc, sizeof(float), (size_t)te * cfg->enc_dim, fp);
                    fclose(fp);
                }
                free(enc);
            }
        }

        if (verify_cpu) {
            tasr_cpu_model_t *cm = tasr_cpu_open(model_path, vad_path);
            if (!cm) { tasr_engine_close(eng); free(pcm); return 1; }
            float *enc_m = NULL, *enc_c = NULL;
            uint32_t te_m = 0, te_c = 0;
            tasr_engine_encode_audio(eng, pcm, n_samples, (uint32_t)li, &enc_m, &te_m, NULL);
            tasr_cpu_encode_audio(cm, pcm, n_samples, (uint32_t)li, &enc_c, &te_c, NULL);
            double cos_v = (te_m == te_c && te_m > 0u) ? tasr_cosine_f32(enc_m, enc_c, (size_t)te_m * cfg->enc_dim) : 0.0;
            float max_d = (te_m == te_c && te_m > 0u) ? tasr_max_abs_f32(enc_m, enc_c, (size_t)te_m * cfg->enc_dim) : 999.0f;
            free(enc_m); free(enc_c);

            tasr_word_t *wm = NULL, *wc = NULL;
            uint32_t nm = 0, nc = 0;
            tasr_engine_transcribe_utterance(eng, pcm, n_samples, lang, beam, &wm, &nm, NULL);
            tasr_cpu_transcribe(cm, pcm, n_samples, lang, beam, &wc, &nc, NULL);
            char *tm = tasr_words_join(wm, nm);
            char *tc = tasr_words_join(wc, nc);
            double wer = 0.0, cer = 0.0;
            tasr_eval_wer_cer(tc, tm, &wer, &cer, NULL, NULL, NULL, NULL);
            printf("verify_cpu: te=%u/%u enc_cosine=%.6f enc_max_abs=%.6f wer_vs_cpu=%.4f cer_vs_cpu=%.4f\n",
                   te_m, te_c, cos_v, max_d, wer, cer);
            printf("  metal: %s\n  cpu:   %s\n", tm ? tm : "", tc ? tc : "");
            free(tm); free(tc);
            tasr_words_free(wm, nm); tasr_words_free(wc, nc);
            tasr_cpu_close(cm);
            tasr_engine_close(eng);
            free(pcm);
            return (cos_v > 0.999) ? 0 : 1;
        }

        int n_runs = bench_n > 0 ? bench_n : 1;
        int n_warm = bench_n > 0 ? warmup_n : 0;
        for (int w = 0; w < n_warm; w++) {
            tasr_word_t *ww = NULL; uint32_t nw = 0;
            if (vad_path) tasr_engine_transcribe_file(eng, pcm, n_samples, lang, beam, &ww, &nw, NULL);
            else tasr_engine_transcribe_utterance(eng, pcm, n_samples, lang, beam, &ww, &nw, NULL);
            tasr_words_free(ww, nw);
        }

        double *tot_ms = calloc((size_t)n_runs, sizeof(double));
        double *enc_ms = calloc((size_t)n_runs, sizeof(double));
        double *dec_ms = calloc((size_t)n_runs, sizeof(double));
        tasr_word_t *last_w = NULL;
        uint32_t last_n = 0;
        tasr_stats_t last_st;
        memset(&last_st, 0, sizeof(last_st));

        for (int r = 0; r < n_runs; r++) {
            tasr_words_free(last_w, last_n);
            last_w = NULL; last_n = 0;
            int rc = vad_path
                ? tasr_engine_transcribe_file(eng, pcm, n_samples, lang, beam, &last_w, &last_n, &last_st)
                : tasr_engine_transcribe_utterance(eng, pcm, n_samples, lang, beam, &last_w, &last_n, &last_st);
            if (rc != 0) {
                fprintf(stderr, "tinyasr: transcribe failed on run %d\n", r);
                free(tot_ms); free(enc_ms); free(dec_ms);
                tasr_engine_close(eng); free(pcm); return 1;
            }
            tot_ms[r] = last_st.total_ms;
            enc_ms[r] = last_st.fbank_ms + last_st.embed_ms + last_st.encoder_ms + last_st.joiner_enc_ms;
            dec_ms[r] = last_st.decode_ms;
        }

        qsort(tot_ms, (size_t)n_runs, sizeof(double), cmp_double);
        qsort(enc_ms, (size_t)n_runs, sizeof(double), cmp_double);
        qsort(dec_ms, (size_t)n_runs, sizeof(double), cmp_double);
        double med_tot = (n_runs & 1) ? tot_ms[n_runs / 2] : 0.5 * (tot_ms[n_runs / 2 - 1] + tot_ms[n_runs / 2]);
        double med_enc = (n_runs & 1) ? enc_ms[n_runs / 2] : 0.5 * (enc_ms[n_runs / 2 - 1] + enc_ms[n_runs / 2]);
        double med_dec = (n_runs & 1) ? dec_ms[n_runs / 2] : 0.5 * (dec_ms[n_runs / 2 - 1] + dec_ms[n_runs / 2]);
        double audio_sec = (double)n_samples / 16000.0;
        double rtfx = med_tot > 0.0 ? (audio_sec * 1e3 / med_tot) : 0.0;

        char *text = tasr_words_join(last_w, last_n);
        double wer = -1.0, cer = -1.0;
        if (ref_text) tasr_eval_wer_cer(ref_text, text ? text : "", &wer, &cer, NULL, NULL, NULL, NULL);

        if (as_json) {
            printf("{\"engine\":\"mlx_asm_metal\",\"device\":");
            print_json_escaped(tasr_engine_device_name(eng));
            printf(",\"arch\":\"%s\",\"weight_mode\":\"%s\",\"metal4\":%d,\"beam\":%u,\"vad\":%d,"
                   "\"audio_s\":%.3f,\"runs\":%d,\"load_s\":%.4f,"
                   "\"median_ms\":%.3f,\"min_ms\":%.3f,\"max_ms\":%.3f,"
                   "\"enc_ms\":%.3f,\"dec_ms\":%.3f,\"rtfx\":%.1f,"
                   "\"weights_mb\":%.2f,\"workspace_mb\":%.2f,\"peak_mb\":%.2f,\"tokens\":%u,\"text\":",
                   cfg->arch == TASR_ARCH_ZAPFORMER ? "zapformer" : "zipformer2",
                   opt.weight_mode == TASR_W_FP16 ? "fp16" : "q4",
                   tasr_engine_metal4_active(eng), beam, vad_path != NULL ? 1 : 0,
                   audio_sec, n_runs, tasr_engine_load_sec(eng),
                   med_tot, tot_ms[0], tot_ms[n_runs - 1],
                   med_enc, med_dec, rtfx,
                   tasr_engine_weights_mb(eng), tasr_engine_workspace_mb(eng), tasr_engine_peak_mb(eng),
                   last_st.n_tokens);
            print_json_escaped(text ? text : "");
            if (ref_text) printf(",\"wer\":%.5f,\"cer\":%.5f", wer, cer);
            printf("}\n");
        } else {
            printf("%s\n", text ? text : "");
            fprintf(stderr,
                "tinyasr [%s | %s | m4=%d | beam=%u]: audio=%.2fs med=%.2fms [%.2f..%.2f] rtfx=%.1fx "
                "(enc=%.2fms dec=%.2fms vad=%.2fms) load=%.3fs w=%.1fMB peak=%.1fMB\n",
                tasr_engine_device_name(eng),
                opt.weight_mode == TASR_W_FP16 ? "fp16" : "q4",
                tasr_engine_metal4_active(eng), beam, audio_sec,
                med_tot, tot_ms[0], tot_ms[n_runs - 1], rtfx,
                med_enc, med_dec, last_st.vad_ms,
                tasr_engine_load_sec(eng), tasr_engine_weights_mb(eng), tasr_engine_peak_mb(eng));
            if (opt.profile_stages) {
                fprintf(stderr, "  stages: fbank=%.3fms embed=%.3fms encoder=%.3fms jenc=%.3fms dec=%.3fms (%u steps)\n",
                        last_st.fbank_ms, last_st.embed_ms, last_st.encoder_ms,
                        last_st.joiner_enc_ms, last_st.decode_ms, last_st.n_decode_steps);
            }
            if (ref_text) fprintf(stderr, "  parity: WER=%.2f%% CER=%.2f%%\n", wer * 100.0, cer * 100.0);
        }

        free(text);
        tasr_words_free(last_w, last_n);
        free(tot_ms); free(enc_ms); free(dec_ms);
        tasr_engine_close(eng);
        free(pcm);
        return 0;
    }
#endif

    tasr_cpu_model_t *cm = tasr_cpu_open(model_path, vad_path);
    if (!cm) { free(pcm); fprintf(stderr, "tinyasr: CPU open failed\n"); return 1; }
    tasr_word_t *words = NULL;
    uint32_t nw = 0;
    tasr_stats_t st;
    if (tasr_cpu_transcribe(cm, pcm, n_samples, lang, beam, &words, &nw, &st) != 0) {
        tasr_cpu_close(cm); free(pcm); return 1;
    }
    char *text = tasr_words_join(words, nw);
    if (as_json) {
        printf("{\"engine\":\"mlx_asm_cpu\",\"audio_s\":%.3f,\"total_ms\":%.3f,\"rtfx\":%.1f,\"text\":",
               st.audio_sec, st.total_ms, st.rtfx);
        print_json_escaped(text ? text : "");
        printf("}\n");
    } else {
        printf("%s\n", text ? text : "");
        fprintf(stderr, "tinyasr [cpu | beam=%u]: audio=%.2fs total=%.2fms rtfx=%.1fx (fbank=%.2f embed=%.2f enc=%.2f dec=%.2f)\n",
                beam, st.audio_sec, st.total_ms, st.rtfx, st.fbank_ms, st.embed_ms, st.encoder_ms, st.decode_ms);
    }
    free(text);
    tasr_words_free(words, nw);
    tasr_cpu_close(cm);
    free(pcm);
    return 0;
}
